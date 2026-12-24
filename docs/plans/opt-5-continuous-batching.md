# Opt-5: Continuous Batching & Multi-Request Scheduling Over `SessionPool` in `ce-serve`

**Status:** Codex-Ready Architecture & Implementation Blueprint  
**Target Hardware:** 1× Intel Arc Pro B70 (`BMG-G31`, 32 GiB GDDR6, ~520–550 GB/s effective GEMV BW)  
**Target Model:** Meta Muse Glimmer 1.5 30B (`FRAC_Q4_256` primary, `EXL3 5.0 bpw` peer, `DBlaze-P8` drafter)  
**Zero-Kernel-Change Guarantee:** Modifies **0 `.cl` files** — all 21/21 embedded `.zebin` ELFs remain byte-identical across `release` and `diagnostic` with `0 B` register spill.

---

## Executive Summary

Today, `ce-serve` serializes every inference call behind a single `ServeEngine::mutex` (`src/serve/engine_adapter.cpp:178`) and only allocates 4 HTTP worker threads (`src/serve/http_server.cpp:240`). When Hermes spawns 2–4 concurrent subagents, Request 2 waits completely idle until Request 1 finishes, and a 16K cold prefill on Request 2 stalls Request 1's SSE stream for ~12.7 s.

Meanwhile, `SessionPool` (`src/model/session_pool.{hpp,cpp}`) is already built and verified on B70 to hold **`4 × 256K` (`22.450 GiB`)** or **`2 × 512K` (`22.191 GiB`)** in `Q4_g64` global KV alongside full QAT weights and `DBlaze-P8`.

Opt-5 eliminates the serialization bottleneck in two clean, composable milestones built on a single core insight — **Shared-Linear + Per-Slot Attention**:

| Milestone | Scope | Key Win on 1× Arc Pro B70 |
|---|---|---|
| **M1 (Core)** | `Scheduler` + `SessionPool` + `GlimmerRunner::batch_forward` (shared 52L linear, per-slot KV attention) + iteration-level chunked prefill (`--prefill-chunk 512`) + `B=1` `W=23` fast path | **`~3.5×` serial concurrency** (`B=4`: `~120+` vs `34.5 tok/s`); **>30× lower concurrent prefill tail latency** (`≤ 450 ms` ITL vs `12,700 ms`); **0% `B=1` regression** (`145–210 tok/s`) |
| **M2 (Batched Spec)** | Resident per-slot `DFlash2Drafter` contexts (`40.6 MiB`/slot, `0 ms` switch) + unified `batch_forward` running `B × (W_sub + 1) ≤ 32` (`2 × W15` or `4 × W7` = 32 rows in ONE 52L weight read) | **`~200–230 aggregate tok/s`** across 2–4 concurrent DBlaze-P8 clients (`1.4–1.6×` over single-user `W=23`, **`6–6.7×`** over serial) with simultaneous streaming and **bit-identical `token_sha256`** |

Both milestones share **one** `GlimmerRunner::batch_forward(...)` primitive and **zero** OpenCL kernel edits.

---

## 1. Current Bottleneck & Hardware-Aware Concurrency Analysis

### 1.1 Exact Bottlenecks in the Current Codebase

1. **Global execution mutex:** `ServeEngine` (`src/serve/engine_adapter.hpp:41`) holds `std::lock_guard lock(mutex)` across the entire `generate()` call (`src/serve/engine_adapter.cpp:178`), blocking concurrent `generate()`, `encode()`, `decode()`, and `decisions()` calls.
2. **Unused `SessionPool`:** `ServeEngine::Model` (`src/serve/engine_adapter.cpp:58-92`) owns a single `GlimmerRunner` / `SpecRunner` using its private `KvCache` and never instantiates `SessionPool`.
3. **4-thread HTTP worker ceiling:** `HttpServer::Impl` (`src/serve/http_server.cpp:240`) hardcodes `std::array<int, 4> active`. With 4 concurrent SSE clients active, `/health`, `/v1/decisions`, and a 5th queued request starve in the TCP listen backlog.

### 1.2 Measured B70 Hardware Budget & Kernel Scaling

Grounded in Phase 2 (`docs/benchmarks/p2-linear-kernels.md`), Phase 4 (`docs/benchmarks/p4-speculative.md`), Phase 5 (`docs/benchmarks/p5-longctx-prefix.md`), and Phase 6 (`docs/benchmarks/p6-final-serve.md`):

- **VRAM capacity (32 GiB / `34,242,297,856 B` Sysman total):**
  - Idle GPU: `43.8 MB` (`0.041 GiB`).
  - Resident QAT INT4 weights + `DBlaze-P8` + scratch + baseline cache: `17.2–18.7 GiB`.
  - `SessionPool` physical KV (`Q4_g64`):
    - Initial slot (`initial_cap = 4096`): `39 × 2080 × 1024 B` (local rings = `83.07 MiB`) + `13 × 4096 × 288 B` (global = `15.34 MiB`) = **`98.4 MiB`/slot** (`393.6 MiB` for 4 slots).
    - Full-grown `4 × 262,144`: `4,258,136,064 B` (`3.97 GiB`), measured peak device VRAM **`22.450 GiB`** (`~9.4 GiB` headroom remaining!).
    - Full-grown `2 × 524,288`: `4,092,002,304 B` (`3.81 GiB`), measured peak device VRAM **`22.191 GiB`**.
  - Resident `DFlash2Drafter` ring context (M2): `5 layers × 2080 slots × (1024 K + 1024 V) × 2 B` = **`40.625 MiB`/slot** (`+121.9 MiB` net for 3 extra resident contexts vs 1 built-in).
- **Bandwidth-bound decode GEMV scaling (`M = 1..32` reads the exact same `13.67 GB` of 52L QAT weights once):**
  - `FRAC_Q4_256` (`N = 19968, K = 6656`, full ms): `M=1`: `0.1308 ms` → `M=8`: `0.1328 ms` (**+1.5%**) → `M=16`: `0.1406 ms` (+7.5%) → `M=24`: `0.1470 ms` (+12.3%) → `M=32`: `0.1597 ms` (+22.1%).
  - `FRAC_Q4_256` (`N = 8704` fused QKV+gate): `M=1`: `0.0379 ms` → `M=8`: `0.0402 ms` (+6.3%) → `M=16`: `0.0450 ms` → `M=32`: `0.0525 ms`.
  - Full 52-layer QAT target forward (BF16 KV, graph replay):
    - `M = 1` (serial): **`29.00 ms`** (`34.48 tok/s`). Linear + LM head ≈ `23.4–25.0 ms`; 52L attention + seams ≈ `4.0–5.6 ms` (~`1.1–2.0 ms` attention at short/medium ctx).
    - `M = 16` (`W15` verify): **`34.07 ms`** (+17.5% for 16× rows).
    - `M = 24` (`W23` verify): **`37.27 ms`** (+28.5% for 24× rows).
    - `M = 32` (`W31` / `2×W15` / `4×W7`): **`~41.5–43.5 ms`** (+43–50% for 32× rows).
  - Full 52-layer `EXL3 5.0 bpw` target forward: `M=1`: **`44.84 ms`**, `M=16`: **`51.80 ms`**, `M=24`: **`56.48 ms`**, `M=32`: **`~62 ms`**.

### 1.3 Core Architectural Insight: Shared-Linear + Per-Slot Attention

Writing a ragged multi-slot attention kernel in `glimmer_attn.cl` risks register spill (attention is already at `256 GRF`, `8 KiB SLM`, `0 B` spill) and complicates tree ancestor masking + SWA ring wrap + 5 KV compression formats.

Instead, observe that **linear projections dominate decode latency (`~23.4–25.0 ms` of `29.0 ms`, >82%)**, while **attention is only `~1.1–2.0 ms` per slot**:

- Pack all `B` active slots' rows (`M = sum(m_b) <= 32`) contiguously in `GlimmerRunner`'s existing 32-row `ScratchPlanner` arena.
- Run **ONE shared pass** across all `M` rows for every row-wise operation: `embed_gather`, `rmsnorm_weighted`, fused `q+k+v+gate` GEMV, `attn_gate_apply`, `o_proj` GEMV, `post_norm_res_pre_norm`, `gate+up` GEMV, `swiglu_bf16`, `down_proj` GEMV, `lm_head` GEMV, and `logit_softcap_topk64`.
- At the attention seam of each layer `i = 0..51`, loop `b = 0..B-1` and call the **existing, unmodified** `slot[b].kv->prepare_qk_and_store(...)` and `slot[b].kv->attend(...)` with row-sliced pointers into the shared `q/k/v/prepared/attn` scratch buffers!

**Why this works with ZERO kernel edits:**
1. `qk_norm_rope_kv_store` (`src/kernels/opencl/glimmer_attn.cl:222-246`) indexes row `r` by `src + (size_t)r * pitch` (with `pitch = stride ? stride : (h < 32 ? 4096 : 256)`), and writes dense `prepared + (r * 32 + h) * 128`. Passing offset base pointers for slot `b`'s slice `[offset_b, offset_b + m_b)` works out of the box for both fused QAT (`stride = 8704`) and separate EXL3 (`stride = 0`).
2. Every `KvCache` in `SessionPool` owns its own `decode_scratch_bytes` buffer, and commands are appended to one in-order Level Zero list — zero buffer aliasing across slots.
3. Both `qat_linear_s8s4_{1..4}` (`src/kernels/opencl/qat_gemv.cl:48-96`) and `exl3_b{4,5,6}_{1..4}` compute each row independently in registers with identical FP32 accumulation regardless of `M ∈ [1, 32]`. **Row `r` in a batched pass is bit-for-bit identical to running solo (`M = 1`).**
4. Captures **>90% of theoretical multi-user throughput** (`~24 ms` linear amortized `B×`; only `~1.5 ms × (B-1)` added for per-slot attention + `~2 ms` direct command-list recording).

### 1.4 Concurrency Modes & Throughput Projections (`B=1` vs `B=2..4`)

| Mode / Workload | Target Rows `M` | Est. Step Time (QAT) | Tokens / Step | Aggregate tok/s (QAT) | Per-User tok/s | vs `B=1` Serial | vs `B=1` W23 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B=1` Serial** (baseline) | 1 | 29.0 ms | 1.0 | 34.5 | 34.5 | 1.00× | 0.24× |
| **`B=1` W23 Spec** (fast path, graph replay) | 24 | 47.0 ms | 6.8 | **145** (210 med) | **145** | 4.20× | **1.00×** |
| **M1: `B=2` Batched Serial** (`use_speculative=false`) | 2 | ~31.0 ms | 2.0 | **~64.5** | ~32.3 | **1.87×** | — |
| **M1: `B=4` Batched Serial** (`use_speculative=false`) | 4 | ~33.5 ms | 4.0 | **~119–124** | ~30.5 | **3.5–3.6×** | — |
| **M2: `B=2` Batched Spec (`2 × W15`)** | 32 | ~62 ms (15.8d + 43v + 3.2c) | ~12.4 (`2×6.2`) | **~200** | **~100** | **5.8×** | **1.38×** |
| **M2: `B=4` Batched Spec (`4 × W7`)** | 32 | ~82 ms (31.6d + 45v + 5.2c) | ~18.4 (`4×4.6`) | **~224** | **~56** | **6.5×** | **1.54×** |
| *Future Opt-5b: `B=4` w/ batched drafter* | *32* | *~62 ms (12d + 45v + 5c)* | *~18.4* | *~297* | *~74* | *8.6×* | *2.05×* |

*Note for `EXL3 5.0 bpw`:* `B=4` serial batched reaches `~81–84 tok/s` (**`3.7×`** vs `22.3`); `B=2` `2×W15` reaches `~168 tok/s` (**`1.54×`** vs W23 `109`); `B=4` `4×W7` reaches `~186 tok/s` (**`1.71×`** vs W23).

**Why M2 matters for default `ce-serve` (with `DBlaze-P8`):**  
If `B=4` concurrent requests fell back to serial batched decode (`~121 tok/s`), aggregate throughput would *drop* below `B=1` `W=23` (`145 tok/s`). Moving directly from M1 to M2 — using resident per-slot `DFlash2Drafter` contexts and `B × (W_sub + 1) ≤ 32` in the **exact same `batch_forward` method** — guarantees that concurrency wins on **both** aggregate throughput (`~200–225+ tok/s`) **and** interactive latency!

### 1.5 Iteration-Level Chunked Prefill (`--prefill-chunk 512`)

- **Problem:** A 16,384-token cold prompt takes `~12,693 ms` (`~1,379 tok/s` on QAT), freezing concurrent decode streams if run atomically.
- **Solution:** Slice long prompts (`prompt.size() >= 512` and `runner.supports_wide_prefill()`) into `512`-token chunks (`~288–371 ms` each on B70). Between every prefill chunk, the scheduler executes `1` batched decode step for all active decoding slots.
- **Result:** Active SSE decode streams see inter-token latency (ITL) **`≤ 450 ms`** instead of **`12,700 ms`** (`>28×` tail-latency reduction), while prefill retains `~85–90%` of raw throughput.
- **Exactness preservation:**
  - `512` is an exact multiple of `PrefixCache::block_tokens` (`256`), `qat_gemm` M-tile (`128`), and `int8_gemm` M-tile (`64`).
  - `gqa_attn_prefill` (DPAS) uses absolute tile boundaries (`p4-graphs-dpas-attn.md`): chunking at `512` preserves bitwise DPAS parity with `1024`-token chunks!
  - Short prompts (`prompt.size() < 512`) **must** keep `wide = false` (`chunk = 32`, `prefill = false`, `/serial` fingerprint) so Phase 3/4/6 short-prompt goldens remain bit-identical.

---

## 2. Scheduler & Engine Architecture (`src/serve/scheduler.{hpp,cpp}`)

### 2.1 Module Topology & Testable Seam (No Monolithic `runtime.cpp`)

Keep serving, scheduling, and model execution cleanly separated:

```
HTTP Workers (16 threads, HttpServer)
  │  encode() / decode() [shared_lock, immutable Tokenizer]
  │  PrefixCache::lookup_longest() [off-GPU, internal mutex]
  ▼
ServeEngine (src/serve/engine_adapter.{hpp,cpp})
  │  std::shared_mutex lifecycle_mutex (exclusive for load/unload, shared for generate/decisions)
  ▼
Scheduler (src/serve/scheduler.{hpp,cpp})  ──►  1 dedicated GPU-owner thread
  │  pure C++ state machine, queue, interleaving, per-request TokenChannel
  │  (compiled into ce_serve → unit-tested locally WITHOUT ocloc!)
  ▼  ISchedulerBackend (abstract interface)
GlimmerBatchBackend (in src/serve/engine_adapter.cpp, compiled only when CE_HAS_OCLOC)
  ├── SessionPool         (src/model/session_pool.{hpp,cpp})
  ├── GlimmerRunner       (src/model/glimmer_runner.{hpp,cpp})
  ├── DFlash2Drafter      (src/model/dflash2.{hpp,cpp})
  └── PrefixCache         (src/model/prefix_cache.{hpp,cpp})
```

### 2.2 Per-Request State Machine & Thread-Safe Token Channel

Each request submitted to `Scheduler::submit(req, on_token)` owns a `std::shared_ptr<RequestContext>`:

```
Queued ──► PrefixLookup (on HTTP thread before submit, or skipped if disabled)
  │
  ▼  (SessionPool::create_session succeeds; active.size() < max_concurrent)
Prefilling ──► [optional restore_prefix on first tick]
  │            ──► [1..K prefill_chunk ticks, interleaved with active decode]
  │            ──► [capture_prefix at block_tokens boundary & N-1]
  │            ──► [emit anchor token #1, record ttft_ms]
  ▼
Decoding ──► [B==1: fast-path graph replay W=23]
  │       ──► [B>=2: shared-linear batch_forward (M1: M=B serial; M2: B*(W_sub+1)<=32 spec)]
  ▼
Finished / Cancelled ──► [destroy SessionPool slot + DFlash2Drafter context immediately]
```

**Non-blocking Token Channel (`TokenChannel` inside `RequestContext`):**
- Protected by a per-request `std::mutex` + `std::condition_variable`:
  - `std::deque<ServeTokenEvent> events;`
  - `std::atomic<bool> cancelled{false};`
  - `bool done = false;`
  - `std::optional<Result<ServeGenerateResult>> final_result;`
- **Scheduler thread** pushes `ServeTokenEvent` into `events` and notifies `cv` — **never waits** for the HTTP thread to write to the socket! A stalled or slow client cannot head-of-line block sibling GPU requests.
- **HTTP worker thread** loops popping `events` and calling `on_token(ev)`:
  - If `on_token(ev)` returns `false` (client closed socket, `SseWriter::cancelled()`, or `server.stop()`), the HTTP worker immediately sets `cancelled.store(true, std::memory_order_release)` and wakes the scheduler CV.
  - The HTTP worker **must** wait until `done == true` before returning from `generate()` so the scheduler has released the slot and will no longer dereference request state.
- **`Tokenizer::Decoder` and `StopBuffer` run per-request inside the scheduler** when emitting each token (negligible ~µs host work). This guarantees stop sequences halt immediately on the exact boundary token without wasting an extra speculative round, and populates `ServeGenerateResult` (`token_ids`, `full_text`, `finish_reason`) in one place with zero race conditions.

### 2.3 Deterministic Scheduler Arbitration Loop

One iteration of `Scheduler::run_loop()`:

1. **Wait when idle:** If `active_.empty() && queue_.empty() && !stopping_`, sleep on `sched_cv_` until a request arrives or `shutdown()` is called.
2. **Reap cancelled requests:** Scan `active_` and `queue_`:
   - Queued & cancelled: remove immediately, mark `done = true`, notify caller.
   - Active & cancelled: call `backend_.release_slot(req.slot)`, mark `done = true`, notify caller.
   - If `stopping_`: cancel all remaining queued and active requests cleanly (returning `ErrorCode::Cancelled`), release all slots, and exit thread.
3. **Admit queued requests:** While `active_.size() < cfg_.max_concurrent && !queue_.empty()`:
   - Peek front `req`. Call `backend_.acquire_slot(req)`.
   - If `ErrorCode::OutOfMemory`:
     - If `!active_.empty()`: break (leave `req` queued until VRAM frees up from a finishing sibling!).
     - If `active_.empty()`: pop `req`, complete with `OutOfMemory`, continue.
   - On success: move `req` into `active_` in state `Prefilling`, record `admit_time`.
4. **Select & execute one GPU step:** Partition `active_` into `prefilling` and `decoding`:
   - **Branch A (`active_.size() == 1 && decoding.size() == 1`):**
     - **Zero-regression `B == 1` fast path!** Calls `backend_.step_single(*decoding[0])` which executes `GlimmerRunner`'s recorded `ZeRecordedGraph::replay()` (at full `W=23` if speculative, or `M=1` graph replay if serial).
   - **Branch B (`decoding.empty() && !prefilling.empty()`):**
     - Execute `backend_.step_prefill_chunk(*prefilling[0])` (FIFO oldest prefilling request, up to `prefill_chunk` tokens, clamped to `PrefixCache` save points).
   - **Branch C (`!decoding.empty() && !prefilling.empty()`):**
     - **Interleave:** Track `bool next_is_prefill_` (or `decode_credits_`, default `1` decode step per `1` prefill chunk):
       - When `next_is_prefill_` is true: run `backend_.step_prefill_chunk(*prefilling[0])`, set `next_is_prefill_ = false`.
       - When `next_is_prefill_` is false: run `step_decode_batch(decoding)`, set `next_is_prefill_ = true`.
   - **Branch D (`decoding.size() >= 2 && prefilling.empty()`):**
     - Run `step_decode_batch(decoding)`:
       - **M1 (or when no slot in `decoding` uses speculation):** call `backend_.step_batch_serial(decoding)` (`M = decoding.size() <= 4`).
       - **M2 (when drafter loaded and `>= 1` slot uses speculation):** assign `W_sub` per speculative slot (`S` spec + `U` serial slots, `sum(m_b) <= 32`):
         - `S == 1`: `W_sub = configured tree_width` (capped so `W_sub + 1 + U <= 32`, i.e., `23` for `U <= 3`).
         - `S == 2, U == 0`: `W_sub = 15` (`16 + 16 = 32` rows).
         - `S == 2, U >= 1`: slot 0 gets `15`, slot 1 gets `7` (`16 + 8 + U <= 26 <= 32`) — or uniform `W_sub = 7`. Use uniform `W_sub = 7` when `S * 16 + U > 32` for deterministic symmetry (`16 + U <= 18` or `S=3..4 -> W_sub = 7`, `4 * 8 = 32` rows).
         - Call `backend_.step_batch_spec(decoding, widths)` which executes: (i) per-slot `drafter.bind_context` + `propose`, (ii) ONE shared `runner.batch_forward(slots, /*capture_taps=*/true)`, (iii) per-slot `verify_tree_exact` + `compact_accepted_path` + `drafter.commit`.
5. **Reap newly finished requests & update metrics:**
   - Any slot reaching EOS, `max_tokens`, `StopBuffer::stopped`, or slot-growth `OutOfMemory` releases its `SessionPool` slot + `DFlash2Drafter` context immediately, populates `ServeGenerateResult`, updates rolling `aggregate_tok_s` and `ServeEngine` stats, and wakes its HTTP worker thread.

### 2.4 Interaction with `PrefixCache`, `/v1/unload`, `/v1/load`, `LiveTap`, & `/v1/decisions`

- **`PrefixCache` (already thread-safe via internal `std::mutex` in `src/model/prefix_cache.cpp:349-410`):**
  - `lookup_longest(...)` runs on the **HTTP worker thread** *before* `Scheduler::submit(...)`, keeping BLAKE3 hashing and NVMe spill disk reads completely off the GPU scheduler thread!
  - The matched `std::optional<PrefixCache::LookupHit>` is moved into `RequestContext`. On the request's first `Prefilling` tick on the GPU thread, `restore_prefix(std::move(*hit), *slot_kv, drafter, 52)` uploads the snapshot into the assigned `SessionPool` slot.
  - `capture_prefix(...)` runs on the GPU thread at `last - last % block_tokens` and `last` (matching `GlimmerRunner::cached_prefill`), followed by `prefix_cache.insert(...)`. (When `spill_dir` is non-empty, `insert` may be handed to a 1-thread bounded async writer queue of depth 2 so NVMe evictions never stall decode; when RAM-only, direct `insert` takes `< 1 ms`.)
  - **Fingerprint parity:** Compute the exact same `PrefixFingerprint`: `checkpoint_id + (wide ? "/dpas" : "/serial")`, `head.format`, `kv_format`, `has_drafter`, `drafter_id`, `block_tokens`.
- **`/v1/unload` and `/v1/load` (`0 B` above idle VRAM guarantee):**
  - `HttpServer` registers `/v1/load` and `/v1/unload` with `exclusive = true` (`std::unique_lock` on `HttpServer::Impl::lifecycle`), so HTTP automatically drains all in-flight generation handlers before invoking `ServeEngine::unload()`.
  - Inside `ServeEngine::unload()`:
    1. Acquire `std::unique_lock` on `lifecycle_mutex`.
    2. Call `model->scheduler->shutdown()` (cancels any residual requests, joins the scheduler thread, verifies `pool.stats().active_sessions == 0`).
    3. `model.reset()` destroys members in strict reverse order: `scheduler` → `backend` → `drafter` → `runner` → `pool` → `weights` (owns `ZeContext`) → `cache` → `tokenizer`.
    4. Sysman VRAM returns to **0 B above idle** (matching Phase 6's `43,835,392 B`).
- **`LiveTap` (`CE_ENABLE_TELEMETRY=1`):**
  - When `--tap-socket` is configured, force `max_concurrent = 1` and serial-only execution (`drafter` disabled) in `ServeEngine::load`, preserving exact per-token ITOK/ITAP framing with zero changes to `LiveTap`.
- **`GET /v1/decisions`:**
  - Add 3 live concurrency fields to `ServeDecisionsSnapshot` (read atomically without waiting for the GPU):
    - `uint32_t active_requests = 0;`
    - `uint32_t queued_requests = 0;`
    - `double aggregate_tok_s = 0.0;` (EWMA or sliding 1-second window over `(total_tokens_emitted_in_step / step_seconds)` across all decoding slots; resets to `0.0` when `active_requests == 0` or after unload, while `last_decode_tok_s` remains per-request).

---

## 3. Exact File-by-File Implementation Specification

### 3.1 `src/model/glimmer_runner.hpp` & `src/model/glimmer_runner.cpp`

Add **three** public methods to `GlimmerRunner` (leaving all existing single-sequence methods and `ZeRecordedGraph` replay untouched!):

```cpp
// In src/model/glimmer_runner.hpp:
struct BatchSlot {
    SessionPool *pool = nullptr;           // Optional; if set, reserves via pool->reserve_session
    uint64_t session_id = 0;               // Used when pool != nullptr
    KvCache *kv = nullptr;                 // Target slot's KV cache (must be non-null)
    std::span<const uint32_t> tokens;      // 1..32 token IDs for this slot
    const WideTreePlan *tree = nullptr;    // nullptr for serial or linear suffix bypass
    bool full_logits = false;              // Copy full softcapped FP32 logits for this slot's rows
};

// Public additions to class GlimmerRunner:
bool supports_wide_prefill() const;
// Runs ONE incremental prefill chunk on the currently bound session (or explicit KvCache*).
// Caller manages chunk boundaries, PrefixCache lookup/insert, and drafter.commit.
// If compute_pred is true, returns the final row's Prediction; otherwise returns empty Prediction.
Prediction prefill_chunk(std::span<const uint32_t> chunk, bool wide, bool compute_pred,
                         bool full_logits, DFlash2Drafter *drafter = nullptr);
// Runs ONE shared-linear + per-slot-attention forward pass for 1..4 slots (total M <= 32).
// Does NOT modify bound session/graphs, preserving B=1 ZeRecordedGraph cache!
// Returns flat vector of size M (slot b owns slice [offset_b, offset_b + slot_b.tokens.size())).
// If capture_taps is true, populates internal feature buffer (accessed via feature_rows(offset_b)).
std::vector<Prediction> batch_forward(std::span<const BatchSlot> slots, bool capture_taps = false);
// Expose tap slice pointer + shared target callbacks for batched M2 Spec/Scheduler use:
DFlash2Drafter::Taps tap_rows(uint32_t row_offset = 0) const;
DFlash2Drafter::Target drafter_target(); // ensures `features` allocated and returns share_target()
```

**Exact implementation rules inside `src/model/glimmer_runner.cpp`:**
1. **`batch_forward(slots, capture_taps)`:**
   - Validate `!slots.empty()`, sum of `slot.tokens.size()` is `M` with `1 <= M <= 32`, every `slot.kv != nullptr`, `slot.kv->compatible(w.ctx.get(), format)`, every token `< w.vocab`, `slot.tree == nullptr || (slot.tree->m == slot.tokens.size() && slot.tree->validate())`.
   - If `capture_taps`, ensure `features` buffer is allocated (`require(bool(features))`).
   - **Pre-reserve all slots BEFORE recording any commands:**
     - For each slot `b`: `pos_b = slot.kv->length(0)`. Reserve `pos_b + m_b` rows via `slot.pool ? slot.pool->reserve_session(slot.session_id, pos_b + m_b, m_b) : slot.kv->reserve(pos_b + m_b, m_b)`.
     - If any reservation fails (e.g., `OutOfMemory`), throw immediately — zero partial GPU state has been modified!
   - Concatenate all `slot.tokens` into pinned `ids` (`uint32_t flat[32]`).
   - Run direct in-order recording on `cmd.get()` (do **NOT** touch `recording`, `p.kv`, `p.pos`, or `p.graphs`!):
     - `embed(flat[0..M])` → `ops.rmsnorm_weighted(l, M, residual, layer[0].norm[0], hidden.bf16, InputLayernorm)`.
     - For `i = 0..51`:
       - `project(i, 0, 4, s.hidden, M, {q, k, v, gate})`.
       - Compute fused QAT offsets (`pitch = 8704 = Q*2 + K*2`):
         ```cpp
         uint32_t offset = 0;
         for (const auto &slot : slots) {
             const uint32_t rm = uint32_t(slot.tokens.size());
             const uint32_t pos_b = slot.kv->length(i); // identical across layers: pos_b
             const float *q_b = w.qat ? (q + size_t(offset) * pitch) : (q + size_t(offset) * Q);
             const float *k_b = w.qat ? (q_b + Q) : (k + size_t(offset) * K);
             const float *v_b = w.qat ? (k_b + K) : (v + size_t(offset) * K);
             float *prep_b = prepared + size_t(offset) * Q;
             float *attn_b = attn + size_t(offset) * Q;
             slot.kv->prepare_qk_and_store(l, i, pos_b, rm, q_b, k_b, v_b, prep_b,
                                           slot.tree, w.qat ? pitch : 0, /*prefill=*/false);
             slot.kv->attend(l, attn_b);
             offset += rm;
         }
         ```
       - Run ONE shared `ops.attn_gate_apply(l, M, attn, w.qat ? (q + Q + 2 * K) : gate, nullptr, gated, w.qat ? pitch : Q)`.
       - Run ONE shared `project(i, 4, 1, s.p2.gated, M, {prepared})` → `post(i, M, false)`.
       - Run ONE shared `project(i, 5, 2, s.hidden, M, {g, u})` → `ops.swiglu_bf16(l, M, g, w.qat ? g + F : u, down, w.qat ? 2 * F : F)`.
       - Run ONE shared `project(i, 7, 1, s.p4.swiglu, M, {prepared})` → `post(i, M, true)`.
       - If `capture_taps` and `i == DFlash2Drafter::tap_layers[tap_index]`: `copy(features_dest[tap_index++], at<BF>(s.residual), M * H * sizeof(BF))`.
     - LM head for all `M` rows: `project(0, 0, 1, s.hidden, M, {raw}, /*head=*/true, /*all=*/true)` → `ops.logit_softcap_topk64(l, M, raw, partial, top, w.vocab, pitch())` → copy `M * count` `TopToken`s to `readback`.
     - For any slot `b` with `slot.full_logits == true`: call `ops.logit_softcap_fp32(l, rm, raw + size_t(offset_b) * pitch(), raw + size_t(offset_b) * pitch(), pitch())` and append `cmd.copy` for each of its `rm` rows into `results[offset_b + r].logits`.
     - `cmd.flush()` once, copy `TopToken`s into `results[0..M-1]`, return `results`.
   - **Important:** When `slot.tree != nullptr`, `slot.kv` enters pending-tree state; the caller MUST call `slot.kv->compact_accepted_path(...)` (or `rollback(...)` for linear bypass) on `cmd` after verification. Provide a small helper `GlimmerRunner::commit_slot_tree(KvCache &kv, uint32_t pos0, std::span<const uint8_t> path)` that submits `kv.compact_accepted_path(impl->cmd.get(), pos0, path, path.size()); impl->cmd.flush();`!
2. **`prefill_chunk(chunk, wide, compute_pred, full_logits, drafter)`:**
   - Runs `impl->run<true>(chunk, compute_pred ? 1 : 0, full_logits, nullptr, wide)` (if `drafter != nullptr`) or `impl->run<false>(...)`, then if `drafter != nullptr`, commits `impl->feature_rows(i)` in 32-row slices to `drafter->commit(...)`.
   - Ensures `impl->pos` matches `impl->kv->length(0)` (so binding a slot, restoring a prefix, running chunks across ticks, and switching to another slot works cleanly).
   - **Critical check:** When `bind_session` switches sessions between prefill chunks, `bind_session` currently does `p.graphs.clear()` (`glimmer_runner.cpp:316`). Add an optimization: cache `ZeRecordedGraph` keyed by `(KvCache* kv_ptr, m, splits)` (clearing only entries for `kv_ptr` inside `kv->invalidate`!) so switching between `B=1` and `B=2` or prefill chunks does **not** discard Slot 0's warm `W=23` graph!

### 3.2 `src/model/dflash2.hpp` & `src/model/dflash2.cpp` (Milestone 2)

Add resident multi-slot draft ring contexts so switching slots in `B=2..4` batched speculation costs **0 bytes PCIe** and **0 ms**:

```cpp
// Public additions to class DFlash2Drafter in src/model/dflash2.hpp:
uint32_t create_context();              // Allocates 5 rings (40.625 MiB), returns id >= 1
void bind_context(uint32_t id);         // O(1) host pointer + pos swap (0 = default built-in)
void destroy_context(uint32_t id);      // Frees device rings; rebinds 0 if id was active
```

**Implementation details in `src/model/dflash2.cpp`:**
- Extract the 5 layer ring buffers (`layers[i].ring` + `pos`) into `struct Context { std::array<BF *, 5> rings{}; uint32_t pos = 0; std::vector<ZeBuffer> owned; };`.
- Context `0` points to the existing default rings allocated during `DFlash2Drafter` construction (100% backwards-compatible with `SpecRunner` and all existing tests!).
- `bind_context(id)` saves `contexts[active_ctx].pos = pos`, sets `active_ctx = id`, sets `pos = contexts[id].pos`, and sets `layers[i].ring = contexts[id].rings[i]` for `i = 0..4`.
- `export_context()` / `import_context()` / `reset()` / `commit()` / `propose()` automatically operate on the currently bound context!

### 3.3 `src/serve/scheduler.hpp` & `src/serve/scheduler.cpp` (New Module)

```cpp
// src/serve/scheduler.hpp
#pragma once
#include "model/prefix_cache.hpp"
#include "serve/http_server.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace ce::serve {

struct SchedulerConfig {
    uint32_t max_concurrent = 4;
    uint32_t prefill_chunk = 512;
    uint32_t decode_steps_per_prefill_chunk = 1;
    uint32_t tree_width = 23;
    bool has_drafter = false;
};

struct SchedulerStats {
    uint32_t active_requests = 0;
    uint32_t queued_requests = 0;
    double aggregate_tok_s = 0.0;
};

struct SlotStepOutcome {
    std::vector<int32_t> emitted_tokens; // 1 for serial, 1..W+1 for spec
    bool eos = false;
    bool failed = false;
    Error error{};
};

// Pure C++ seam so Scheduler is unit-tested in host-only test_serve_api (no ocloc).
class ISchedulerBackend {
  public:
    virtual ~ISchedulerBackend() = default;
    // Per-slot opaque handle owned by backend (wraps SessionPool slot + draft ctx + SuffixCache + Decoder + StopBuffer).
    struct SlotHandle { uint64_t id = 0; };

    virtual Result<SlotHandle> acquire_slot(const ServeGenerateRequest &req,
                                            std::optional<PrefixCache::LookupHit> prefix_hit) = 0;
    virtual void release_slot(SlotHandle slot) = 0;
    // Returns true when prefill is complete (and sets first_token + cached_tokens).
    virtual Result<bool> step_prefill_chunk(SlotHandle slot, uint32_t chunk_limit,
                                            int32_t &first_token, uint32_t &cached_tokens) = 0;
    // B == 1 fast path (uses recorded ZeRecordedGraph at full tree_width or M=1).
    virtual SlotStepOutcome step_single(SlotHandle slot, uint32_t remaining) = 0;
    // B >= 2 batched decode (M1 serial OR M2 spec with assigned per-slot widths; width==0 => serial).
    virtual std::vector<SlotStepOutcome> step_batch(std::span<const SlotHandle> slots,
                                                    std::span<const uint32_t> remaining,
                                                    std::span<const uint32_t> tree_widths) = 0;
    // Decode token ID -> UTF-8 piece & apply stop sequences for one slot.
    virtual bool format_and_emit(SlotHandle slot, int32_t token_id, bool &is_eos,
                                 bool &stopped, std::string &piece, std::string &finish_reason) = 0;
    virtual void finalize_metrics(const ServeGenerateResult &res, uint32_t decode_steps) = 0;
};

class Scheduler {
  public:
    Scheduler(ISchedulerBackend &backend, SchedulerConfig cfg);
    ~Scheduler();

    // Blocking per-request entry called by HTTP worker threads (concurrently!).
    // Calls on_token on the caller's thread as tokens arrive; returns when finished/cancelled.
    Result<ServeGenerateResult> run(const ServeGenerateRequest &req,
                                    std::optional<PrefixCache::LookupHit> prefix_hit,
                                    const std::function<bool(const ServeTokenEvent &)> &on_token);
    void shutdown(); // Drains/cancels all requests and joins the scheduler thread.
    SchedulerStats stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ce::serve
```

**Key invariants in `src/serve/scheduler.cpp`:**
- `Scheduler` spawns 1 `std::thread` in its constructor and joins it in `shutdown()` / destructor.
- Every `on_token(ev)` callback runs on the **calling HTTP worker thread**, never on the scheduler thread.
- If `on_token(ev)` returns `false`, the HTTP worker sets `ctx->cancelled = true`, notifies `sched_cv_`, and waits for `ctx->done == true` (so the slot is guaranteed released before `run()` returns).
- **Per-slot `aggregate_tok_s`:** Track a rolling window (e.g., last 16 decode steps or 1.0 s window) of `(emitted_decode_tokens, step_duration_s)`. Reset to `0.0` when `active_requests == 0`.
- **Width assignment helper** (`assign_batch_widths(slots, cfg)`):
  - If `!cfg.has_drafter`: all `0` (serial M1).
  - Let `S` = count of slots with `use_speculative`, `U = slots.size() - S`.
  - If `S == 0`: all `0`.
  - If `S == 1`: speculative slot gets `std::min(cfg.tree_width, 31u - U)` rounded down to `w % 8 == 7` (so `W=23` for `U <= 3`).
  - If `S == 2 && U == 0`: both get `std::min(cfg.tree_width, 15u)` (`2 × 16 = 32` rows!).
  - Otherwise (`S >= 2 && S * 16 + U > 32`, including `S = 3, 4`): all speculative slots get `7` (`4 × 8 = 32` rows!).

### 3.4 `src/serve/http_server.hpp` & `src/serve/http_server.cpp`

1. In `src/serve/http_server.hpp`:
   - Add to `ServeDecisionsSnapshot`:
     ```cpp
     uint32_t active_requests = 0;
     uint32_t queued_requests = 0;
     double aggregate_tok_s = 0.0;
     ```
   - Change `HttpServer` constructor to `explicit HttpServer(size_t workers = 16);` (default `16`, preserving zero-arg construction!).
2. In `src/serve/http_server.cpp`:
   - Replace `std::array<int, 4> active{-1, -1, -1, -1};` with `std::vector<int> active;` initialized to `workers` entries of `-1`.
   - Everything else (`std::shared_mutex lifecycle`, `exclusive` routes `/v1/load` & `/v1/unload`, `stop()` shutting down all active fds) works unchanged!

### 3.5 `src/serve/openai_api.cpp`

- In `snapshot(const ServeDecisionsSnapshot &s)` (`src/serve/openai_api.cpp:494-518`):
  - Add `"aggregate_tok_s", s.aggregate_tok_s` to the `Object` initializer.
  - Add `add("active_requests", s.active_requests);` and `add("queued_requests", s.queued_requests);`.
  - Total keys in `/v1/decisions` JSON increases from `20` to **`23`** (update `tests/test_serve_api.cpp:255` accordingly!).

### 3.6 `src/serve/engine_adapter.hpp` & `src/serve/engine_adapter.cpp`

1. In `src/serve/engine_adapter.hpp`:
   - Extend `ServeConfig`:
     ```cpp
     uint32_t max_concurrent = 4;
     uint32_t max_slot_context = 262144;
     uint32_t prefill_chunk = 512;
     ```
   - Replace `mutable std::mutex mutex;` with:
     ```cpp
     mutable std::shared_mutex lifecycle_mutex;
     mutable std::mutex stats_mutex;
     ```
2. In `src/serve/engine_adapter.cpp`:
   - Implement `GlimmerBatchBackend final : public ISchedulerBackend` owning:
     - `SessionPool pool` (`SessionPoolConfig{kv, cfg.max_concurrent, std::min(4096u, cfg.max_slot_context), cfg.max_slot_context, /*vram_kv_budget_bytes=*/0}`)
     - `GlimmerRunner runner` (`weights, kv`)
     - `std::unique_ptr<DFlash2Drafter> drafter` (allocated if `!cfg.model.drafter_path.empty()` and no `tap`)
     - `DFlash2Drafter::Target shared_target` (from `runner.drafter_target()`)
     - Per-slot host map `std::map<uint64_t, SlotState>` holding: `session_id`, `draft_ctx_id`, `prompt_tokens`, `prefill_pos`, `wide_prefill`, `save_boundary`, `save_repeat`, `PrefixFingerprint`, `std::optional<PrefixCache::LookupHit> pending_hit`, `SpecOptions opt`, `SuffixCache suffix`, `int32_t anchor`, `text::Tokenizer::Decoder decoder`, `StopBuffer stop`, `uint32_t completion_tokens`, `uint32_t max_tokens`.
   - **Important `DraftKey` invariant:** Keep `opt.sampling.key = {req.seed, 0}` and `opt.draft.key = {req.seed, 0}` (NEVER mix internal slot/request ID into `DraftKey`) so concurrent runs match standalone single-client `token_sha256`!
   - **Important `B == 1` fast path (`step_single`):**
     - Binds `runner.bind_session(&pool, slot.session_id)` (preserving cached `ZeRecordedGraph` for that `KvCache*`!).
     - When speculative: binds `drafter->bind_context(slot.draft_ctx_id)`, runs `propose` → `runner.spec_verify` (graph replay at `W=23`!) → `verify_tree_exact` → `runner.spec_commit`!
     - When serial: calls `runner.decode_step(slot.anchor, slot.opt.needs_logits())` (graph replay at `M=1`!) → `target_draw`.
   - **Important `B >= 2` batched path (`step_batch`):**
     - Builds `std::vector<BatchSlot> batch_slots` (for each slot: if `tree_width > 0`, runs `drafter->bind_context` + `suffix.lookup` + `drafter->propose` with `W_sub`; else passes `{slot.anchor}` with `tree = nullptr`).
     - Calls `runner.batch_forward(batch_slots, /*capture_taps=*/any_spec)` ONCE for all `B` slots!
     - Loops per slot to run `target_draw` (serial) or `verify_tree_exact` + `commit_slot_tree` / `rollback` + `drafter->commit(runner.tap_rows(row_offset), rows_b, path)` (speculative), updating `slot.anchor` and `slot.suffix`.
   - **Important `ServeEngine::Model` destruction order:**
     ```cpp
     struct ServeEngine::Model {
         text::Tokenizer tokenizer;
         PrefixCache cache;
         KvFormat kv;
         GlimmerWeights weights; // owns ZeContext — must be destroyed AFTER pool/runner/drafter!
         SessionPool pool;
     #if CE_ENABLE_TELEMETRY
         std::unique_ptr<LiveTap> tap;
     #endif
         std::unique_ptr<GlimmerBatchBackend> backend;
         std::unique_ptr<Scheduler> scheduler;
         ~Model() {
             if (scheduler) scheduler->shutdown();
         }
     };
     ```
     Reverse field destruction order: `scheduler` (joined, 0 active slots) → `backend` (destroys `drafter` & `runner`) → `tap` → `pool` (0 slots) → `weights` (frees all slabs + `ZeContext`) → `cache` → `tokenizer`. Guarantees **0 B above idle VRAM** on `/v1/unload`!
   - **`ServeEngine::generate`:**
     - Takes `std::shared_lock lock(lifecycle_mutex);` (concurrent!).
     - Validates `model`, `prompt_tokens`, `max_tokens <= config.max_slot_context`.
     - If `model->cache` enabled and `prompt_tokens.size() > 1` (and no `LiveTap`): runs `model->cache.lookup_longest(fp, prompt_tokens.first(N - 1))` **right here on the HTTP worker thread** before calling `model->scheduler->run(req, std::move(hit), on_token)`.
   - **`ServeEngine::decisions`:**
     - Takes `std::shared_lock lock(lifecycle_mutex);` + reads `stats_mutex` + `model->scheduler->stats()` + Sysman VRAM. Never waits for in-flight inference!

### 3.7 `apps/serve/main.cpp`

Add CLI options (validated before `ServeEngine` construction):
- `--max-concurrent <N>` (`1 <= N <= 8`, default `4`)
- `--max-slot-context <N>` (`4096 <= N <= 1048576`, default `262144`)
- `--prefill-chunk <N>` (`256 <= N <= 1024 && N % 256 == 0`, default `512`)

If `CE_ENABLE_TELEMETRY` and `--tap-socket` is non-empty, clamp `config.max_concurrent = 1` (or reject `--max-concurrent > 1` with a clear error message).

### 3.8 `CMakeLists.txt`

- Add `src/serve/scheduler.cpp` to `add_library(ce_serve STATIC ...)` so both `ce-serve` and host-only `test_serve_api` link it cleanly with `-Wall -Wextra -Wpedantic` and zero warnings.

### 3.9 Tests (`tests/test_serve_api.cpp` & `tests/contract/test_runner_b70.cpp`)

1. **`tests/test_serve_api.cpp` (host-only, no `ocloc` required):**
   - Update `CHECK(snapshot.object().size() == 23 ...)` and assert `active_requests`, `queued_requests`, `aggregate_tok_s` fields.
   - Add `scheduler_concurrency()` test suite exercising `Scheduler` + a deterministic `MockBatchBackend`:
     1. **4-client true batching:** Launch 4 concurrent `run()` calls; verify `step_batch` receives `slots.size() == 4` (not serialized `1,1,1,1`) and all 4 clients receive exact expected token sequences with zero cross-talk.
     2. **Queue admission & overflow:** Set `max_concurrent = 2`, launch 4 concurrent requests; verify `active_requests <= 2`, `queued_requests` rises to `2`, and all 4 complete cleanly.
     3. **Chunked-prefill interleaving:** Slot 0 decoding while Slot 1 requires 4 prefill chunks; verify Slot 0 continues receiving tokens *between* Slot 1's prefill chunks (interleaved, zero head-of-line stall!).
     4. **Isolated mid-stream cancellation:** 4 active requests; Request 1 returns `false` from `on_token` on token 2; verify ONLY Slot 1 is released immediately while Slots 0, 2, 3 complete with 100% intact output!
     5. **`B=1` fast-path routing:** Single active request calls `step_single` (never `step_batch`).
     6. **Batched speculative width allocation:** Verify `assign_batch_widths` gives `W=23` for `S=1`, `W=15` for `S=2, U=0`, and `W=7` for `S=3,4`, always satisfying `sum(m_b) <= 32`.
     7. **Clean `shutdown()` / `/v1/unload` drain:** Verify `active_requests == 0`, `queued_requests == 0`, and all acquired slots released on shutdown.
2. **`tests/contract/test_runner_b70.cpp` (live B70 GPU test, `CE_RUNNER_GPU`):**
   - Add `test_batch_forward_parity()`:
     - Using synthetic QAT and EXL3 weights + `SessionPool` with `B = 1, 2, 4` distinct prompts of **different lengths** (testing heterogeneous `pos_b` across local SWA + global NoPE layers!).
     - Verify `batch_forward` (both serial `m_b = 1` and wide-tree `m_b = 8` / `16` with `commit_slot_tree`) produces **bit-identical** top-64 tokens and FP32 logits (`ndiff == 0`) compared to running each prompt standalone cold on a fresh `GlimmerRunner`!
     - Verify zero cross-session KV leakage (mutating/rolling back Slot 0 never alters Slot 1..3 outputs).
     - Verify `prefill_chunk(512)` matches `prefill(1024)` bit-for-bit on a 1,536-token prompt.

---

## 4. Exactness, Isolation & Invariant Guarantees

| Invariant | Enforcement Mechanism |
|---|---|
| **Bit-identical `token_sha256` across `B=1, 2, 4`** | Row-independent GEMV (`qat_linear_s8s4_*`, `exl3_b*`), per-slot unmodified `KvCache`, fixed `DraftKey{seed, 0}`, exact `verify_tree_exact` (no MZE), absolute DPAS prefill tile boundaries, `< 512` short prompts stay `/serial`. |
| **Zero cross-session KV leakage** | Each request holds an exclusive `SessionPool` slot + exclusive `DFlash2Drafter` context ID; `release_slot` destroys both on completion or cancellation. |
| **0% `B=1` single-user regression** | `B == 1` routes directly to `step_single` using `ZeRecordedGraph::replay()` at full configured `W=23`; graph cache keyed by `KvCache*` avoids unnecessary re-recording. |
| **0 B register spill & 21/21 `.zebin` parity** | Zero `.cl` kernel edits in Opt-5; all 21 embedded module SHA-256s match Phase 6 across `release` and `diagnostic`. |
| **Zero-cost production isolation (`CE_ENABLE_TELEMETRY=0`)** | No telemetry branches, atomics, or tap symbols in `release` hot path; `LiveTap` forces `max_concurrent = 1` only when `--tap-socket` is enabled in `diagnostic`. |
| **0 B above idle on `/v1/unload`** | `HttpServer` exclusive route lock drains handlers → `Scheduler::shutdown()` joins GPU thread & destroys all `SessionPool` slots → `Model` reverse destruction frees `ZeContext`. |

---

## 5. Sequential B70 A/B Benchmark & Acceptance Gate

### 5.1 Pre-Flight Hygiene on `compute-b70` (`<user>@<b70-host>`)

1. Confirm GPU is idle (`xe-serve` stopped, port `8000` free, no render clients, Sysman VRAM ≈ `43.8 MB`).
2. Clean Ninja build of **both** `release` and `diagnostic` presets with **0 compiler warnings**.
3. Run `ctest --preset release -V` and `ctest --preset diagnostic -V`: **19/19+ CTests PASS** on both presets (including the new `batch_forward` B70 parity test and local concurrent scheduler tests).
4. Verify all **21/21 embedded `.zebin` SHA-256** match between `release` and `diagnostic` (`0 B` spill on all production modules; planted control spills `5,056 B`).

### 5.2 Sequential Live HTTP SSE Benchmark Matrix

Launch `build/release/ce-serve` on loopback port `18080`:
```bash
r=$HOME/llm/models/muse-glimmer
build/release/ce-serve \
  --checkpoint "$r/Muse-Glimmer-1.5-30B-INT4" \
  --drafter "$r/DBlaze-P8" \
  --kv q4_g64 --tree-width 23 --tree-temp 1.4 --suffix-copy \
  --prefix-ram-gb 6 --max-concurrent 4 --max-slot-context 262144 --prefill-chunk 512 \
  --host 127.0.0.1 --port 18080
```

Use the 4 Phase 4/6 domain prompts (`math`, `coding`, `json_edit`, `prose`, `max_tokens=256`, `seed=42`, `top_k=64`, `top_p=0.95`, `stream=true`) plus the 16,384-token Phase 5/6 cold prompt:

| Gate | Benchmark Case | Pass Criteria |
|---|---|---|
| **Gate A: `B=1` Zero Regression** | 1-client sequential run of the 4 prompts (`T=0` & `T=1`, `W=23`, cold & warm) on `--max-concurrent 4` vs `--max-concurrent 1` | Pooled & median tok/s within `±2%` of Phase 6 (`~145` pooled / `~210` median greedy); **4/4 exact `token_sha256` match** |
| **Gate B: Concurrent Serial Scaling (M1)** | `B = 1`, `B = 2`, `B = 4` concurrent SSE clients with `use_speculative: false`, `T=0` (4 distinct prompts) | **`≥ 1.85×`** aggregate tok/s at `B=2` (`≥ 63 tok/s`); **`≥ 3.2×`** aggregate tok/s at `B=4` (`≥ 110 tok/s`); **every client matches standalone cold `token_sha256` bit-for-bit** |
| **Gate C: Concurrent Speculative Scaling (M2)** | `B = 1` (`W=23`), `B = 2` (`2×W15`), `B = 4` (`4×W7`) concurrent SSE clients with DBlaze-P8 (`T=0` & `T=1`, 4 distinct prompts) | `B=2` aggregate **`≥ 180 tok/s`** (`≥ 5.2×` serial, beats `B=1` `W=23`); `B=4` aggregate **`≥ 200 tok/s`** (`≥ 5.8×` serial, beats `B=1` `W=23`); **every client matches standalone cold `token_sha256` bit-for-bit**; `/v1/decisions` reports `active_requests == B` and live `aggregate_tok_s` |
| **Gate D: Long-Prefill + Live Decode Tail Latency** | Client 0 streams 256 tokens (`coding` prompt); 200 ms after Client 0 starts, Client 1 submits a **16,384-token cold prompt** (`max_tokens=32`) | Client 0 max inter-token latency (ITL) **`≤ 600 ms`** (vs `~12,700 ms` unchunked!); both clients match standalone `token_sha256` |
| **Gate E: Isolated Client Cancel** | Launch 4 concurrent SSE clients; forcefully close Client 1's TCP socket after 10 deltas | Client 1 slot freed within `≤ 200 ms`; Clients 0, 2, 3 complete with **3/3 exact `token_sha256`**; `/v1/decisions` returns `active_requests == 0, queued_requests == 0` |
| **Gate F: Standby & `0 B` VRAM Recovery** | `POST /v1/unload` → check Sysman VRAM → `POST /v1/load` → run smoke completion | Unloaded Sysman VRAM returns to **0 B above idle** (`~43.8 MB`); reload succeeds `200 OK` and reproduces exact output |

### 5.3 Benchmark Receipt Requirements (`AGENTS.md` §7)

Record all results in `docs/benchmarks/opt-5-continuous-batching.md` + `docs/benchmarks/opt-5-continuous-batching.json`, including:
- Exact CLI commands, GPU MHz, board power (W), package & VRAM temp (°C), peak Sysman VRAM (GiB) for `B = 1, 2, 4`.
- Pooled and median aggregate tok/s, per-client tok/s, TTFT ms, ITL p50/p99/max ms (especially Gate D!), mean `τ`, and per-client `token_sha256` matched against standalone cold hashes.
- Build preset CTest results (`release` & `diagnostic`) and embedded 21/21 `.zebin` SHA-256 parity confirmation.
