# Opt-4 Architecture & Implementation Blueprint: Single-Graph Full Speculative Round Capture

> **Target GPU:** Intel Arc Pro B70 (`BMG-G31`, `8086:e223`, 32 Xe2-cores, 24 MiB L2, 608 GB/s GDDR6, `compute-b70`)  
> **Driver / Loader Pin:** `intel-compute-runtime 26.44.40734.8` (`libze_intel_gpu.so.1.18.40734`) + `level-zero-loader 1.34.0`  
> **Target Model & Drafter:** Meta Muse Glimmer 1.5 30B (`FRAC_Q4_256` INT4 QAT & `EXL3` 5.0 bpw) + `DBlaze-P8` / `assistant-shark`  
> **Target Impact:** **`-1.5 to -2.0 ms/round`** (**`+3.3% to +4.9%`** decode tok/s; QAT `W=23` greedy `144.3 → ~150+ tok/s`, `T=1` `135.5 → ~141+ tok/s`)  
> **Status:** Implementation-ready design specification (zero code changes in this doc)

---

## 1. Exact Round Breakdown & Synchronization Audit (Phase 4 Baseline)

One non-bypass wide-tree speculative round (`W=23`, `m=24`, BF16 KV, `graph=true`, `full_logits=false`) in the current Phase 4 `SpecRunner` (`propose()` → `verify()` → `commit()`) executes **4 separate GPU submissions**, **4 host-blocking GPU synchronizations**, **2 dynamic Level Zero command-list Create+Destroy cycles**, **~251+ dynamic host kernel appends** (QAT) / **~373+** (EXL3), and **3 unpinned stack-memory PCIe transfers**.

### 1.1 Per-Phase Trace of Current `SpecRunner`

| # | Phase & Source Location | Command List Lifecycle | Host↔Device Copies | Kernel Appends (Host CPU) | Host Sync | Measured Cost (QAT `W=23` Greedy) |
|---|---|---|---|---|---|---:|
| **1** | **`SpecRunner::propose()`** → [`DFlash2Drafter::propose()`](file://~/Projects/custom-engine/src/model/dflash2.cpp#L412-L454) | **Creates & destroys** fresh regular in-order list (`Commands cmd`) every round (`zeCommandListCreate` / `Close` / `Reset` / `Destroy`) | **H2D 64 B** (`ids[16]` on **non-pinned** host stack); **D2H 512 B** (`result[128]` on **non-pinned** host stack) | **~169** (QAT mixed S8/S4) or **~271** (EXL3) appended from scratch (~1,000+ `zeKernelSetArgumentValue` calls) | **SYNC #1:** `zeCommandQueueSynchronize` | **7.99 ms** (incl. ~0.70–0.95 ms host/sync/create overhead) |
| **—** | Host gap 1 (`propose()` → `verify()`) | GPU idle | — | Unpack `result[128]` → `WideTreePlan`, `tree.validate()`, optional `SuffixCache::merge()`, copy 208 B into `host` (`StepState`) | — | (included in draft/verify) |
| **2** | **`SpecRunner::verify()`** → [`GlimmerRunner::spec_verify()`](file://~/Projects/custom-engine/src/model/glimmer_runner.cpp#L414-L466) | **Cached `ZeRecordedGraph`** keyed by `(m, split_k)` (`ZE_extension_record_replay_graph` or Regular replay) | **H2D 208 B** (`host` → `state`, HostPinned); **D2H 12,288 B** (`24 × 64 × 8 B` `TopToken`s, Device → HostPinned) | **0** on steady state (replays ~520 captured target kernels + 5 D2D tap copies) | **SYNC #2:** `zeEventHostSynchronize` + `zeEventHostReset` | **37.27 ms** (incl. ~0.18–0.30 ms D2H + host verify/bubble) |
| **—** | Host gap 2 (`verify()` → `commit()`) | GPU idle | — | Copy `12 KiB` out of `readback` into heap `std::vector<Prediction>(24)`, run CPU `verify_tree_exact()` | — | (included in verify) |
| **3a** | **`SpecRunner::commit()`** → [`GlimmerRunner::commit_path()`](file://~/Projects/custom-engine/src/model/glimmer_runner.cpp#L569-L576) → [`KvCache::compact_accepted_path()`](file://~/Projects/custom-engine/src/model/kv_cache.cpp#L395-L425) | Reuses unrecorded regular list `GlimmerRunner::cmd` (`Close` / `Execute` / `Sync` / `Reset`) | None (path passed by value as 32-byte kernel arg per launch) | **52 sequential** 1-workgroup `kv_compact` launches (fires whenever `path[keep-1] != keep-1`, i.e. almost every tree round) | **SYNC #3:** `zeCommandQueueSynchronize` | **~0.40–0.50 ms** (part of `1.73 ms` commit) |
| **3b** | **`SpecRunner::commit()`** → [`DFlash2Drafter::commit()`](file://~/Projects/custom-engine/src/model/dflash2.cpp#L382-L411) | **Creates & destroys** a **second** fresh regular in-order list (`Commands cmd`) every round | **H2D `keep` B** (`map` on **non-pinned** host stack; `1..16` B for trees) | **30** (QAT: `concat` + S8 `fc` + `cast` + `rmsnorm` + 5×(`k`+`v`+`rope`)) or **50** (EXL3) appended from scratch | **SYNC #4:** `zeCommandQueueSynchronize` | **~1.23–1.33 ms** (part of `1.73 ms` commit: ~0.60 ms DRAM BW + ~0.55 ms host/sync overhead) |

### 1.2 Quantifying Where the `1.73–1.80 ms` Commit + Sync Gaps Come From

On `compute-b70`, `/sys/devices/system/cpu/cpufreq/boost = 0` (Zen 3 Ryzen 5950X locked to base clock), which makes per-round Level Zero command-list construction and synchronous host round-trips expensive. Phase 4.1 ([`p4-graphs-dpas-attn.md`](file://~/Projects/custom-engine/docs/benchmarks/p4-graphs-dpas-attn.md)) already proved that graph-capturing ~520 target kernels saves **`~2.0 ms/step`** (`~3.85 µs/kernel` of host/driver overhead).

Breaking down the measured **`46.99 ms/round`** QAT `W=23` greedy baseline (`7.99` draft + `37.27` verify + `1.73` commit, `τ = 6.78`, `144.29 tok/s`, from [`p4-speculative.md`](file://~/Projects/custom-engine/docs/benchmarks/p4-speculative.md)):

1. **Unavoidable GPU work inside `commit()` (`~0.58–0.65 ms`):**
   - `DFlash2Drafter::commit()` reads `fc` (`6656 × 33280` S8 = `221.5 MB`) + 5 layers × (`k_proj` + `v_proj` = `2 × 1024 × 6656` S8 = `68.2 MB`) = **`~290 MB`**. At ~500 GB/s effective B70 decode bandwidth, this floor is **`~0.58 ms`** (explaining why EXL3 target's `commit_ms` is `~0.2 ms` lower at `1.45–1.56 ms`: EXL3 uses S4 for `k_proj`/`v_proj`, cutting 34 MB!).
2. **Eliminable overhead across the full round (`~1.70–2.30 ms` total):**
   - **`DFlash2Drafter::propose()` unrecorded ~169 kernels + `Create/Destroy` + non-pinned copies + SYNC #1 bubble:** **`~0.70–0.95 ms/round`**.
   - **Verify→Commit SYNC #2 bubble + `12 KiB` D2H top-64 transfer + `std::vector<Prediction>` heap copy + CPU `verify_tree_exact`:** **`~0.18–0.30 ms/round`**.
   - **`kv_compact` 52 serial 1-WG launches + SYNC #3 (`GlimmerRunner::commit_path`):** **`~0.40–0.50 ms/round`** (actual data moved is only `52 × 7 × 1024 B = 372 KiB` → **`~0.75 µs`** of DRAM bandwidth; 99.8% of this time is launch/sync overhead!).
   - **`DFlash2Drafter::commit()` unrecorded 30 kernels + `Create/Destroy` + non-pinned copy + SYNC #4:** **`~0.42–0.55 ms/round`**.
   - **Minus fixed-`M=16` padding cost in graph-captured `dflash_commit`:** **`~0.03–0.08 ms/round`** (see §2.2 — `dflash_linear_s8` and `qat_linear_s8s4_2` are 10–19× below the B70 INT8 XMX compute ridge, so running `M=16` instead of `M=7` reads the exact same 290 MB weight bytes!).
   - **Net expected reduction:** **`-1.65 to -2.20 ms/round`** (hitting the `-1.5 to -2.0 ms/round` target cleanly).

---

## 2. Single-Graph Architecture on Level Zero 1.34.0

### 2.1 Available Level Zero 1.34.0 Primitives on `compute-b70`

Verified from [`level-zero-loader-audit.md`](file://~/Projects/custom-engine/docs/research/level-zero-loader-audit.md) and [`ze_loader.hpp`](file://~/Projects/custom-engine/src/xpu/ze_loader.hpp):

- **`ZE_extension_record_replay_graph v1.0`** (`zeGraphCreateExt`, `zeCommandListBeginCaptureIntoGraphExt`, `zeCommandListEndGraphCaptureExt`, `zeGraphInstantiateExt`, `zeCommandListAppendGraphExt`): already wrapped by [`ZeRecordedGraph`](file://~/Projects/custom-engine/src/xpu/ze_graph.hpp#L21-L35) with automatic fail-safe fallback to `GraphBackend::Regular` (closed reusable in-order command list).
- **`ZE_experimental_mutable_command_list v1.1`**: **not needed** for Opt-4! Passing dynamic per-round parameters (`pos`, `anchor`, `seed`, `request_id`, `temperature`, `top_k`, `top_p`, `remaining`, `copy_tokens`) via a single pinned **208-byte `DeviceRoundState`** H2D copy inside the graph avoids driver-experimental mutation overhead and keeps `GraphBackend::Regular` and `GraphBackend::Extension` 100% identical in code path (matching Phase 4.1's `StepState` pattern).
- **`ZE_experimental_event_pool_counter_based` / `ZEX_counter_based_event`**: optional micro-optimization later, not required to cut 4 syncs → 1 sync; `ZeRecordedGraph::replay()`'s single host-visible event wait already has <15 µs overhead when called once per ~45 ms round.

### 2.2 Evaluation of Level A vs. Level B

| Dimension | **Level A — 2-Graph Split** (`[Draft + Bridge + Verify]` + `[Compact + DraftCommit]`) | **Level B — Full 1-Submission Round Graph** (`[Draft + Bridge + Verify + DeviceVerify + Compact + DraftCommit]`) |
|---|---|---|
| **Submissions / Host Syncs per Round** | **2** submissions, **2** syncs | **1** submission, **1** sync |
| **PCIe Traffic per Round** | H2D: `208 B + 64 B` (`272 B`); D2H: **`12,288 B`** (`24 × 64` top-64) | H2D: **`208 B`** (`DeviceRoundState`); D2H: **`176 B`** (`DeviceRoundResult`, or `144 B` without `path`) |
| **Draft→Verify Host Sync** | **Eliminated** (on-device `dflash_tree_to_step_state` bridge) | **Eliminated** (same bridge kernel) |
| **Verify→Commit Host Sync** | **Present** (host runs `verify_tree_exact`) | **Eliminated** (1-WG 128-GRF `dflash_verify_tree` kernel) |
| **52-Layer KV Compaction** | Fused 1-launch 52-WG `kv_compact_all` | Fused 1-launch 52-WG `kv_compact_all` |
| **Draft Commit (`fc` + 5×KV)** | Captured in Graph 2 (fixed `M=16` or bucketed `M∈{8,16}`) | Captured in same single Graph (fixed `M=16`, masked `dflash_rope_round` writes only `keep` rows) |
| **Bit-Exact `T=1` Top-p/Gumbel Risk** | **Zero** (CPU `target_sampling.cpp` unchanged) | **Low, strictly verified** (FP64 sequential `sum`/`cum` + SplitMix64 on GPU; must pass 10,000+ randomized tests + `36/36` parity) |
| **Expected Savings vs. Phase 4** | **`-1.40 to -1.80 ms/round`** | **`-1.70 to -2.20 ms/round`** (extra `-0.25 to -0.40 ms` for ~75 LoC OpenCL) |
| **Supports `temperature_for_row` (dyn temp)** | Yes (host callback runs between Graph 1 and Graph 2) | Fallback to unfused/split path (automatic via `can_run_fused_round()`) |

### 2.3 Recommended Architecture: **Level B as Primary Fast Path (with Clean Fallback)**

**Recommend Level B** (`1 submission`, `1 sync`, `208 B H2D`, `176 B D2H`) for all standard speculative rounds (`graph=true`, `!options.needs_logits()`, `!options.sampling.temperature_for_row`, `!copy.bypass`), while retaining the existing 3-phase `propose()` / `verify()` / `commit()` path for:
- `--no-graph` or `--split-round` (A/B benchmarking and phase timing),
- `options.needs_logits()` (`--full-logits`, or `T > 0` with `top_k == 0 || top_k > 64`),
- `options.sampling.temperature_for_row` (dynamic temperature in `ce-serve`),
- `copy.bypass == true` (long ≥16-token suffix copy linear verification, which skips drafting completely and already uses `GlimmerRunner`'s cached linear verify graph).

**Why fixed `M = 16` inside `dflash_commit` is both bit-exact and virtually free:**
1. **Upper bound guarantee:** Any validated `WideTreePlan` has `kMaxTreeDepth = 15` (`depth[0]=0`, max descendant depth `15`), so `keep` is strictly bounded to **`1 <= keep <= 16 = DFlash2Drafter::block`**. Every tree commit always fits in **one single 16-row pass** (never loops!).
2. **Bit-exactness proof:** Across every linear backend used by `DFlash2Drafter`:
   - `dflash_concat_taps_round`: independent per row; writes `0` for `r >= keep` (safe, finite, zero OOB tap reads).
   - `qat_quant_g256`: independent per `(row, group)`.
   - `dflash_linear_s8` ([`dflash2.cl:60-89`](file://~/Projects/custom-engine/src/kernels/opencl/dflash2.cl#L60-L89)): already computes both 8-row DPAS tiles (`lo[0..7]` and `hi[8..15]`) over a shared weight load; row `r < keep` uses identical `a`, `b`, `ws`, `sa[r * groups + g]` for `rows=16` vs `rows=keep`.
   - `qat_linear_s8s4_2` ([`qat_gemv.cl:47-90`](file://~/Projects/custom-engine/src/kernels/opencl/qat_gemv.cl#L47-L90)): `acc[0]` (rows `0..7`) and `acc[1]` (rows `8..15`) execute identical arithmetic per row `r < keep` as `qat_linear_s8s4_1` / `qat_linear_s8s4_2`.
   - `exl3_b{4,5,6}_2` & `exl3_gemv_*` ([`exl3_gemv.cl`](file://~/Projects/custom-engine/src/kernels/opencl/exl3_gemv.cl)): identical `splits` (`128 / 16 = 8`), exact `int32` partial sums, independent per row `r < keep`.
   - `dflash_cast` & `rmsnorm_weighted`: strictly per row.
   - `dflash_rope_round`: reads `count = rr->keep` and returns immediately for `row >= count`, so **only `[pos .. pos + keep - 1]` are written into `layers[0..4].ring`**!
3. **Roofline cost:** `dflash_linear_s8` at `M=16` has arithmetic intensity `32 OPs/B` vs B70 INT8 XMX ridge `603.6 OPs/B` (**18.9× below compute ridge**); `qat_linear_s8s4_2` at `M=16` is `64 OPs/B` (**9.4× below ridge**). Weight traffic (`290 MB` QAT / `255 MB` EXL3) is **identical** for `M=7` and `M=16`!

### 2.4 End-to-End Single-Graph Dataflow

```
Host CPU (before replay):
  1. Optional SuffixCache::lookup() -> if copy.bypass, run existing linear bypass path
  2. target.reserve_for_spec(pos + m, m)   // may grow KV & bump graph_generation
  3. If cached_generation != target.graph_generation(): round_graphs.clear()
  4. Fill pinned host_round (208 B): draft_ids[0]=anchor, copy_tokens, seed, req, pos,
     top_p, anchor, width, m, split_k, scoring_mode, tree_temp, ze_beta, temp, top_k,
     remaining, copy_count
  5. Lookup/record round_graphs[{width, split_k}] -> graph->replay()

==================== ONE RECORDED LEVEL ZERO GRAPH (0 intermediate syncs) ====================
  [Stage 0] H2D Copy (208 B): host_round (HostPinned) -> dev_round (Device)

  [Stage 1] DFlash-2 Draft (5L, M=16):
            - target.embed(list, dev_round->draft_ids, drafter.res)
            - 5 layers: rmsnorm -> conv_proj -> conv(0) -> Q/K/V -> dflash_rope_round(dev_round)
                        -> dflash_attn_noncausal_round(dev_round) -> O -> conv(1) + res
                        -> MLP (gate/up/swiglu/down + conv(0/1) + res)
            - final rmsnorm -> target.head(list, drafter.normalized, drafter.logits)
            - dflash_topk16 (stage 0 + 1) -> bf16_linear(selector)
            - dflash_bigram_score_round(dev_round) -> dflash_build_wide_tree_round(dev_round)

  [Stage 2] Bridge + On-Device Suffix Merge (1 WG × 16 threads, 128 GRF, 0 B spill):
            - dflash_tree_to_step_state(drafter.plan, dev_round, target.state)
              * If copy_count > 0: exact iterative SuffixCache::merge into StepState
              * Populates StepState::{token_ids, pos, m, tree_mode=1, split_k, depths, parent, anc_mask}
              * No kv->expand_step() needed (anc_mask already computed!)

  [Stage 3] Muse Glimmer 1.5 Target Verify (52L, M=width+1):
            - target.record_forward_spec(list, m, split_k, /*copy_readback=*/false)
              * embed_gather -> input_layernorm -> 52 layers (with 5 D2D tap copies to features)
              * lm_head (m rows) -> logit_softcap_topk64 -> logit_topk64_merge
              * Top-64 stays in device L2 (s.head.top) — NO 12 KiB D2H copy!

  [Stage 4] On-Device Exact Verification (1 WG × 16 threads, 128 GRF, 0 B spill):
            - dflash_verify_tree(target.state, drafter.plan, target.head_top, dev_round, dev_result)
              * Greedy (T==0) or FP64 top-k/top-p + SplitMix64 Gumbel-max (T>0)
              * Respects remaining budget, EOS {200001, 200008}, fail-closed NaN/plan error check
              * Writes dev_result (176 B): emitted[32], path[32], keep, eos, err, needs_compact

  [Stage 5a] Fused Parallel 52-Layer KV Compaction (52 WGs × 16 threads, 128 GRF, 0 B spill):
            - kv_compact_all(kv_table_dev, dev_round, dev_result, global_slot_words)
              * Single parallel launch across all 52 layers! Early-out if !needs_compact.

  [Stage 5b] Draft Context Commit (M=16 fixed, masked KV store):
            - dflash_concat_taps_round(features[0..4], dev_result, drafter.taps)
            - fc linear (M=16) -> dflash_cast (16) -> rmsnorm_weighted (16)
            - 5 layers: k_proj (16) -> v_proj (16) -> dflash_rope_round(dev_round, dev_result, heads=8)
              * Writes ONLY rows [0 .. dev_result->keep - 1] into layers[0..4].ring!

  [Stage 6] D2H Copy (176 B): dev_result (Device) -> host_result (HostPinned)
==============================================================================================

Host CPU (after 1 sync):
  6. Check host_result->err (throw if != 0; KV/draft host cursors remain untouched!)
  7. target.publish_spec_round(pos, m, keep)  // updates kv->layers[0..51].{end, oldest}, target.pos
  8. drafter.advance_length(keep)             // drafter.pos += keep
  9. If options.suffix_copy: update suffix.observe() & suffix.append(emitted[0..keep-1])
 10. anchor = emitted[keep - 1]; phase = (eos || remaining == keep) ? Idle : Draft; return VerifiedPath
```

### 2.5 Clean Interactions: Graph Cache Keying, Invalidation, PrefixCache, SessionPool, Suffix Copy

1. **Graph Cache Keying:**
   - Cache map inside `SpecRunner`: `std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ze::ZeRecordedGraph>> round_graphs` keyed by **`(width, split_k)`**.
   - `width ∈ {7, 15, 23, 31}` (`m = width + 1`), `split_k = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u)) ∈ {16, 32, 64, 128}`.
   - **Invariant:** `scoring_mode`, `tree_temp`, `ze_beta`, `temperature`, `top_k`, `top_p`, `seed`, `request_id`, `pos`, `anchor`, `remaining`, and `copy_tokens` are ALL read from `DeviceRoundState` at runtime — **zero re-recording** when switching `T=0 ↔ T=1`, `BestFirstTemp ↔ ZE`, `copy off ↔ on`, or changing prompts/seeds!
2. **Unified Generation-Based Invalidation (`GlimmerRunner::graph_generation()`):**
   - `DFlash2Drafter` allocates all device buffers once in its constructor and never reallocates them.
   - `GlimmerRunner` adds `uint64_t graph_gen = 0;` and helper `void invalidate_graphs() { graphs.clear(); ++graph_gen; }` called everywhere `graphs.clear()` is currently invoked:
     - `reserve_kv()` on `end > kv->capacity()`
     - `reserve()` on `arena` growth (`m > batch && !large_arena`)
     - `bind_session()` (switching `SessionPool` slot or returning to private `owned` cache)
     - `kv->invalidate` callback (`Change::Buffers`, `Change::Imported`, `Change::Destroyed`)
     - `cached_prefill()` on prefix hit restore
     - `set_graph()` on backend change
   - `SpecRunner` tracks `uint64_t cached_graph_gen = 0;` and executes `if (cached_graph_gen != target.graph_generation()) { round_graphs.clear(); cached_graph_gen = target.graph_generation(); }` **after** `target.reserve_for_spec(pos + m, m)` and **before** graph lookup/replay.
3. **KvCache Pointer Table Sync:**
   - `KvCache` owns a `416`-byte device buffer `ZeBuffer layer_ptrs` (`uint64_t[52]`) populated in constructor and updated at the end of `Impl::grow()` before `cap = next` (with a synchronous `zeCommandListAppendMemoryCopy` on the grow list). Because `grow()` triggers `invalidate(Change::Buffers)` → `invalidate_graphs()`, `layer_ptrs` is always synchronized before any graph runs.
4. **PrefixCache & SessionPool (`suspend()` / `resume()`):**
   - `PrefixCache` export/import only runs during `prefill()` at committed boundaries (no pending trees). `restore_prefix` calls `invalidate_graphs()` so the next decode round records against the restored/grown KV buffers.
   - `SpecRunner::suspend()` / `resume()` call `target.bind_session(...)`, which bumps `graph_gen` and clears `round_graphs` cleanly; `drafter.import_context()` copies into existing `layers[i].ring` allocations without changing their addresses.
5. **EOS & `max_tokens` (`remaining`) Boundary:**
   - `remaining` is passed in `DeviceRoundState::remaining` (`>= 1`). `dflash_verify_tree` terminates its loop as soon as `is_eos || keep >= rs->remaining`, setting `rr->eos = is_eos` on the actual last emitted token `emitted[keep - 1]`. Both `kv_compact_all` and `dflash_rope_round` commit **exactly `keep` rows** — identical to Phase 4's `accepted.keep = std::min(remaining, accepted.keep)`.
6. **Suffix Copy Interaction:**
   - `copy.bypass == true` (long ≥16-token match, linear verify of `16`/`24`/`32` rows): skips the fused tree graph and runs the existing linear bypass path (which reuses `GlimmerRunner`'s cached linear verify graph, rolls back target KV, and commits draft features). Does NOT invalidate `round_graphs`.
   - `!copy.bypass && copy.count > 0` (short 1–8 token suffix match): passes `copy_count` and `copy_tokens[0..copy_count-1]` in `DeviceRoundState`; `dflash_tree_to_step_state` performs the exact iterative `SuffixCache::merge` on-device inside the single graph! After sync, host updates `suffix.observe()` and `suffix.append(emitted)` identically to Phase 4.

---

## 3. Exact File-by-File Implementation Specification

### 3.1 Shared POD Structs — [`src/xpu/ze_graph.hpp`](file://~/Projects/custom-engine/src/xpu/ze_graph.hpp)

Add two standard-layout, trivial structs (mirrored byte-for-byte in `spec_round.cl` and `dflash2.cl`):

```cpp
// Mirrored in spec_round.cl and dflash2.cl. Uploaded once per round (H2D).
struct alignas(8) DeviceRoundState {
    int32_t  draft_ids[16];    // offset   0 (64 B): [0]=anchor, [1..15]=201818
    int32_t  copy_tokens[16];  // offset  64 (64 B): short suffix-copy candidates
    uint64_t seed;             // offset 128 ( 8 B)
    uint64_t request_id;       // offset 136 ( 8 B)
    uint64_t pos;              // offset 144 ( 8 B): committed prefix length
    double   top_p;            // offset 152 ( 8 B): TargetSampling.top_p in (0, 1]
    int32_t  anchor;           // offset 160 ( 4 B): == draft_ids[0]
    uint32_t width;            // offset 164 ( 4 B): W in {7, 15, 23, 31}
    uint32_t m;                // offset 168 ( 4 B): width + 1
    uint32_t split_k;          // offset 172 ( 4 B): attention split bucket in {16, 32, 64, 128}
    uint32_t scoring_mode;     // offset 176 ( 4 B): 0=BestFirstTemp, 1=ZeroEntropyGumbel
    float    tree_temp;        // offset 180 ( 4 B)
    float    ze_beta;          // offset 184 ( 4 B)
    float    temperature;      // offset 188 ( 4 B): 0=greedy, >0=keyed Gumbel-max
    uint32_t top_k;            // offset 192 ( 4 B): 1..64 when temperature > 0
    uint32_t remaining;        // offset 196 ( 4 B): max_tokens remaining (>= 1)
    uint32_t copy_count;       // offset 200 ( 4 B): 0..15 non-bypass suffix candidates
    uint32_t _pad;             // offset 204 ( 4 B)
};
static_assert(std::is_trivial_v<DeviceRoundState> && std::is_standard_layout_v<DeviceRoundState>);
static_assert(sizeof(DeviceRoundState) == 208);

// Mirrored in spec_round.cl and dflash2.cl. Copied once per round (D2H).
struct alignas(4) DeviceRoundResult {
    int32_t  emitted[32];      // offset   0 (128 B): accepted + bonus/miss/EOS IDs
    uint8_t  path[32];         // offset 128 ( 32 B): strictly increasing tree row indices
    uint32_t keep;             // offset 160 (  4 B): committed count (0 on err, else 1..min(16, remaining))
    uint32_t eos;              // offset 164 (  4 B): 1 iff emitted[keep-1] in {200001, 200008}
    uint32_t err;              // offset 168 (  4 B): 0=ok, 1=NaN target logit, 2=invalid draft plan
    uint32_t needs_compact;    // offset 172 (  4 B): 1 iff keep > 0 && path[keep-1] != keep-1
};
static_assert(std::is_trivial_v<DeviceRoundResult> && std::is_standard_layout_v<DeviceRoundResult>);
static_assert(sizeof(DeviceRoundResult) == 176);
```

Also add indirect-access flag constant to [`src/xpu/ze_loader.hpp`](file://~/Projects/custom-engine/src/xpu/ze_loader.hpp):
```cpp
inline constexpr uint32_t ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE = 1u << 1;
```

### 3.2 New 128-GRF OpenCL Module — `src/kernels/opencl/spec_round.cl`

Compile in [`CMakeLists.txt`](file://~/Projects/custom-engine/CMakeLists.txt) under `ce_model`:
```cmake
ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/spec_round.cl
    HEADER_OUT spec_round.hpp SYMBOL spec_round GRF_MODE 128)
```
**Strict hardware target:** `128 GRF`, **`0 B` register spill**, `< 4 KiB` SLM, no `-cl-fast-relaxed-math` (preserve strict IEEE FP64).

Contains **three** `SIMD16` (`intel_reqd_sub_group_size(16)`) kernels:

#### Kernel 1: `dflash_tree_to_step_state` (Grid `(1, 1, 1)`, Group `(16, 1, 1)`)
- **Arguments:** `(global const int *plan, global const DeviceRoundState *rs, global StepState *st)`
- **Behavior (lane 0):**
  1. Always initialize scalar header: `st->pos = (uint)rs->pos; st->m = rs->m; st->tree_mode = 1u; st->split_k = rs->split_k;`.
  2. **Fail-closed guard on invalid draft plan (`plan[0] == -2`):** fill safe in-bounds dummy rows (`token_ids[i] = 0`, `depths[i] = 0`, `parent[i] = (i ? 0 : -1)`, `anc_mask[i] = (1u | (1u << i))`) and `return;` (leaving `plan[0] == -2` intact for `dflash_verify_tree` to report `err = 2`).
  3. **Fast path (`rs->copy_count == 0`):** copy `plan[0..m-1]` → `st->parent[i]`, `plan[32+i]` → `st->token_ids[i]`, `plan[64+i]` → `st->depths[i]`, `plan[96+i]` → `st->anc_mask[i]`.
  4. **On-device `SuffixCache::merge` (`rs->copy_count > 0`):**
     - `uint copy_len = min(rs->copy_count, min(15u, m - 1u));`
     - Match shared prefix starting from `match_parent = 0` (`protect = 1u`), computing `shared` and `match_parent`.
     - If `shared == copy_len`: fall through to fast-path copy.
     - Otherwise mark `left = copy_len - shared` unprotected trailing nodes from `m - 1` down to `1` in bitmask `drop`.
     - Execute exact iterative preorder DFS using local/private 32-entry arrays `st_old[32], st_row[32], st_next[32]` (depth bounded by `<= 15`), emitting merged `parent`, `token_ids`, `depths`, `anc_mask` directly into `st`! (Exact bitwise match to [`SuffixCache::merge`](file://~/Projects/custom-engine/src/model/suffix_cache.cpp#L74-L121).)

#### Kernel 2: `dflash_verify_tree` (Grid `(1, 1, 1)`, Group `(16, 1, 1)`)
- **Arguments:** `(global const StepState *st, global const int *plan, global const Candidate *top, global const DeviceRoundState *rs, global DeviceRoundResult *out)`
- **SLM:** `local double l_logits[64]; local double l_probs[64]; local int l_ids[64];` (`1,280 B` SLM total — tiny!).
- **Behavior:**
  1. Check `plan[0] == -2`: if so, lane 0 sets `out->keep = 0; out->eos = 0; out->err = 2u; out->needs_compact = 0;` and all lanes `return;`.
  2. `uint node = 0, keep = 0, err = 0, is_eos = 0;`
  3. Loop:
     - **Greedy (`rs->temperature == 0.0f`):**
       - `Candidate c0 = top[node * 64];`
       - `int token = c0.id;` (100% identical to `target_draw` in [`target_sampling.cpp:108-109`](file://~/Projects/custom-engine/src/model/target_sampling.cpp#L108-L109)).
     - **Sampled (`rs->temperature > 0.0f`):**
       - `uint k = rs->top_k;` (`1 <= k <= 64`).
       - Each lane `lane = get_local_id(0)` loads up to 4 entries `i = lane, lane+16, lane+32, lane+48` (`i < k`):
         - Check `isnan(top[node * 64 + i].value)` → `int any_nan = sub_group_any(bad);` if `any_nan`, set `err = 1u; break;`.
         - `l_logits[i] = (double)top[node * 64 + i].value / (double)rs->temperature;`
         - `l_ids[i] = top[node * 64 + i].id;`
       - `barrier(CLK_LOCAL_MEM_FENCE);`
       - **Tie-order safeguard (lane 0):** if any adjacent pair has `l_logits[i] == l_logits[i+1] && l_ids[i] > l_ids[i+1]`, insertion-sort into strict `better` order (almost never triggers; guarantees exact parity with `std::sort(..., better)`).
       - **Nucleus (`rs->top_p < 1.0`):**
         - All 16 lanes compute `l_probs[i] = exp(l_logits[i] - l_logits[0])` for `i < k`.
         - `barrier(CLK_LOCAL_MEM_FENCE);`
         - **Lane 0 sums in exact sequential order `0..k-1`** (eliminating FP64 reduction re-association vs CPU!):
           ```opencl
           double sum = 0.0;
           for (uint i = 0; i < k; ++i) sum += l_probs[i];
           double thresh = rs->top_p * sum;
           double cum = 0.0;
           uint count = 0;
           do { cum += l_probs[count++]; } while (count < k && cum < thresh);
           k = count;
           ```
         - Broadcast `k = sub_group_broadcast(k, 0);`
       - **Keyed Gumbel-max (parallel across 16 lanes):**
         - `ulong draw_pos = rs->pos + (ulong)keep + 1UL;`
         - `ulong key_base = mix64(mix64(mix64(rs->seed) ^ rs->request_id) ^ draw_pos);`
         - Each lane tracks its local `(best_score, best_id)` over `i = lane; i < k; i += 16`:
           - `double u = ((double)(mix64(key_base ^ (uint)l_ids[i]) >> 12) + 0.5) * 0x1p-52;`
           - `double score = l_logits[i] - log(-log(u));`
           - Update `(best_score, best_id)` using exact `score > best_score || (score == best_score && l_ids[i] < best_id)`.
         - Reduce across 16 lanes: `double gmax = sub_group_reduce_max(best_score);` then `int token = sub_group_reduce_min(best_score == gmax ? best_id : INT_MAX);`!
     - **Record & advance (lane 0, broadcast `next_node`):**
       - `out->path[keep] = (uchar)node;`
       - `out->emitted[keep] = token;`
       - `++keep;`
       - `is_eos = (token == 200001 || token == 200008) ? 1u : 0u;`
       - If `is_eos || keep >= rs->remaining`: break!
       - Find child: `uint child = node + 1; while (child < st->m && (st->parent[child] != (int)node || st->token_ids[child] != token)) ++child;`
       - If `child == st->m`: break!
       - `node = child;`
  4. **Finalize (lane 0):**
     - If `err`: `out->keep = 0; out->eos = 0; out->err = err; out->needs_compact = 0;`
     - Else: `out->keep = keep; out->eos = is_eos; out->err = 0; out->needs_compact = (keep > 0 && out->path[keep - 1] != (uchar)(keep - 1)) ? 1u : 0u;`

#### Kernel 3: `kv_compact_all` (Grid `(52, 1, 1)`, Group `(16, 1, 1)`)
- **Arguments:** `(global const ulong *layer_ptrs, global const DeviceRoundState *rs, global const DeviceRoundResult *rr, uint global_slot_words)`
- **Indirect Access:** Host calls `zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE)` once at kernel creation!
  - *(Note: if `zeGraphInstantiateExt` on NEO `26.44.40734.8` ever rejects an indirect-access kernel during graph instantiation, `ZeRecordedGraph` automatically falls back to `GraphBackend::Regular`, OR `kv_compact_all` can be replaced with 4 launches of a 13-pointer direct-argument `kv_compact_group13` kernel with zero indirect access! Validate both in `test_graph_b70.cpp`.)*
- **Behavior:**
  ```opencl
  SIMD16 kernel void kv_compact_all(global const ulong *layer_ptrs,
      global const DeviceRoundState *rs, global const DeviceRoundResult *rr,
      uint global_slot_words) {
      if (!rr->needs_compact) return;
      uint layer = get_group_id(0);
      uint l = get_local_id(0);
      uint sliding = (layer % 4u != 3u) ? 1u : 0u;
      uint words = sliding ? 256u : global_slot_words; // 1024 B / 4 = 256 uints for local BF16
      uint pos = (uint)rs->pos;
      uint keep = rr->keep;
      global uint *kv = (global uint *)(uintptr_t)layer_ptrs[layer];
      for (uint r = 0; r < keep; ++r) {
          uint from = pos + (uint)rr->path[r];
          uint to   = pos + r;
          if (sliding) { from %= 2080u; to %= 2080u; }
          for (uint j = l; j < words; j += 16u)
              kv[to * words + j] = kv[from * words + j];
      }
  }
  ```
  *(Exact same forward-walk non-aliasing proof as [`kv_compact`](file://~/Projects/custom-engine/src/kernels/opencl/glimmer_attn.cl#L407-L415): strictly increasing `path[r] >= r`, disjoint lane offsets `j = l + 16*k`, safe across SWA ring wrap!)*

### 3.3 Minimal Additions to [`src/kernels/opencl/dflash2.cl`](file://~/Projects/custom-engine/src/kernels/opencl/dflash2.cl)

Keep all 11 existing kernel names and ABIs **100% unchanged**. Refactor the 5 position/anchor-dependent kernel bodies into `inline` helpers and add **5 `_round` wrapper entrypoints** reading from `DeviceRoundState` / `DeviceRoundResult`:

1. `dflash_concat_taps_round(a, b, c, d, e, const DeviceRoundResult *rr, ushort *out)`:
   - Grid `16 * H / 16 = 6656`, group `16`.
   - `uint r = i / H; if (r >= rr->keep) { out[0]=out[H]=out[2*H]=out[3*H]=out[4*H]=0; return; }`
   - Otherwise exact same gather using `rr->path[r]`.
2. `dflash_rope_round(x, v, weight, out, const DeviceRoundState *rs, const DeviceRoundResult *rr, uint heads)`:
   - Grid `16 * heads`, group `16`.
   - `uint count = rr ? rr->keep : 16u; if (i / heads >= count) return;`
   - Calls shared `inline dflash_rope_impl(..., (uint)rs->pos, heads)`.
3. `dflash_attn_noncausal_round(q, kv, out, const DeviceRoundState *rs)`:
   - Calls shared `inline dflash_attn_noncausal_impl(q, kv, out, (uint)rs->pos)`.
4. `dflash_bigram_score_round(top, pitch, const DeviceRoundState *rs, hp, pred, succ, scores)`:
   - Calls shared `inline dflash_bigram_score_impl(top, pitch, rs->anchor, hp, pred, succ, scores)`.
5. `dflash_build_wide_tree_round(top, pitch, scores, const DeviceRoundState *rs, plan)`:
   - Calls shared `inline dflash_build_wide_tree_impl(top, pitch, scores, rs->anchor, rs->width, rs->scoring_mode, rs->tree_temp, rs->ze_beta, rs->seed, rs->request_id, rs->pos, plan)`.

**GRF & Spill Check:** Because all 5 `_round` kernels share the exact same inlined bodies and only load a few scalars from `rs`/`rr`, `dflash2.cl` stays at `256 GRF`, **`0 B` spill**, and `4,480 B` SLM!

### 3.4 C++ Interface Changes Across Modules

#### [`src/model/kv_cache.hpp`](file://~/Projects/custom-engine/src/model/kv_cache.hpp) & [`src/model/kv_cache.cpp`](file://~/Projects/custom-engine/src/model/kv_cache.cpp)
- Add `ZeBuffer layer_ptrs` (`52 * sizeof(uint64_t) = 416 B`, Device memory) inside `KvCache::Impl`, populated in constructor and updated inside `Impl::grow()` whenever any global layer buffer is replaced.
- Add 3 methods (friend-accessible to `GlimmerRunner`):
  1. `const uint64_t *device_layer_table() const;` — returns `static_cast<const uint64_t *>(impl_->layer_ptrs.data())`.
  2. `uint32_t global_slot_words() const;` — returns `impl_->global_bytes / 4`.
  3. `void publish_committed_tree_step(uint32_t layers, uint32_t pos, uint32_t m, uint32_t keep);` — updates host cursors after a single-graph speculative round:
     ```cpp
     require(pos <= impl_->cap && m <= impl_->cap - pos && keep <= m && layers <= impl_->layers.size(),
             "unreserved KV round");
     for (uint32_t i = 0; i < layers; ++i) {
         auto &s = impl_->layers.at(i);
         require(s.end == pos && !s.tree, "KV round position mismatch");
         if (config.layer_is_local(i) && pos + m > ring_slots)
             s.oldest = std::max(s.oldest, pos + m - ring_slots);
         s.end = pos + keep;
         s.tree.reset();
     }
     ```

#### [`src/model/dflash2.hpp`](file://~/Projects/custom-engine/src/model/dflash2.hpp) & [`src/model/dflash2.cpp`](file://~/Projects/custom-engine/src/model/dflash2.cpp)
- Load the 5 new `_round` kernels in `Kernels` constructor (same `dflash_group_size` = `16`).
- Add `private: friend class SpecRunner;` recording methods (zero change to public `propose()` / `commit()`!):
  1. `void record_propose(List list, const Target &target, const ze::DeviceRoundState *dev_round);`
     - Appends Stage 1 onto `list` using `dev_round->draft_ids` (no host copy!), `dflash_rope_round(..., nullptr, ...)`, `dflash_attn_noncausal_round`, `dflash_bigram_score_round`, `dflash_build_wide_tree_round`.
  2. `void record_commit(List list, const Taps &taps, const ze::DeviceRoundState *dev_round, const ze::DeviceRoundResult *dev_result);`
     - Appends Stage 5b onto `list` at fixed `rows = 16`: `dflash_concat_taps_round`, `linear(fc, 16)`, `dflash_cast(16)`, `rmsnorm_weighted(16)`, and 5×(`linear(k, 16)` + `linear(v, 16)` + `dflash_rope_round(..., dev_round, dev_result, 8u)`).
  3. `const int32_t *device_plan() const;` — returns `impl->plan`.
  4. `void advance_length(uint32_t keep);` — validates `keep <= block && impl->pos + keep <= (1u << 20)` and sets `impl->pos += keep;`.

#### [`src/model/glimmer_runner.hpp`](file://~/Projects/custom-engine/src/model/glimmer_runner.hpp) & [`src/model/glimmer_runner.cpp`](file://~/Projects/custom-engine/src/model/glimmer_runner.cpp)
- Add `uint64_t graph_gen = 0;` and `void invalidate_graphs() { graphs.clear(); ++graph_gen; }` (replace every `graphs.clear()` call with `invalidate_graphs()`).
- Add `private` (`friend class SpecRunner`) helpers:
  1. `bool graph_enabled() const;` & `ze::GraphBackend graph_backend() const;`
  2. `uint64_t graph_generation() const;`
  3. `void reserve_for_spec(uint32_t m);` — validates `!pending_tree && m <= batch && pos + m <= KvCache::context_limit`, calls `reserve(m)`.
  4. `ze::StepState *device_step_state();` — returns `impl->state`.
  5. `const TopToken *device_head_top() const;` — returns `impl->at<TopToken>(impl->s.head.top)`.
  6. `DFlash2Drafter::Taps spec_feature_taps() const;` — returns `impl->feature_rows(0)`.
  7. `const uint64_t *kv_layer_table() const;` & `uint32_t kv_global_slot_words() const;`
  8. `void record_spec_verify(ze::ze_command_list_handle_t list, uint32_t m, uint32_t splits);`
     - Sets `recording = list; host->split_k = splits;` (restored on scope exit), runs `forward<true>` for `m` rows with `copy_readback = false` (skipping the `12 KiB` D2H copy!).
  9. `void publish_spec_round(uint32_t m, uint32_t keep);`
     - Calls `kv->publish_committed_tree_step(w.layers.size(), pos, m, keep)` and advances `pos += keep; pending_tree = false;`.

#### [`src/model/spec_runner.hpp`](file://~/Projects/custom-engine/src/model/spec_runner.hpp) & [`src/model/spec_runner.cpp`](file://~/Projects/custom-engine/src/model/spec_runner.cpp)
- Own:
  - `spec_round` module (`xpu::spec_round`) + 3 kernels (`dflash_tree_to_step_state`, `dflash_verify_tree`, `kv_compact_all` with `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`).
  - `ZeBuffer host_round_buf` (208 B, `HostPinned`), `dev_round_buf` (208 B, `Device`), `dev_result_buf` (176 B, `Device`), `host_result_buf` (176 B, `HostPinned`).
  - `std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<ze::ZeRecordedGraph>> round_graphs;`
  - `uint64_t cached_graph_gen = 0;`
- Add public method:
  ```cpp
  // Single-graph full speculative round (Draft + Verify + Compact + Commit).
  // Automatically falls back to split propose/verify/commit when required
  // (suffix bypass, --no-graph, full_logits, dynamic temperature, top_k > 64).
  VerifiedPath step(uint32_t remaining, bool *was_bypass = nullptr);
  ```
- **Exact `can_run_fused_round()` predicate:**
  ```cpp
  bool can_run_fused_round() const {
      if (!target.graph_enabled() || options.needs_logits() ||
          bool(options.sampling.temperature_for_row))
          return false;
  #if CE_ENABLE_TELEMETRY
      if (target.is_telemetry_active()) return false;
  #endif
      return true;
  }
  ```
- **Inside `SpecRunner::step(uint32_t remaining, bool *was_bypass)`:**
  1. Validate `phase == Phase::Draft && remaining > 0`.
  2. `copy = options.suffix_copy ? suffix.lookup() : SuffixCache::Copy{};`
  3. If `was_bypass`: `*was_bypass = copy.bypass;`
  4. If `copy.bypass || !can_run_fused_round()`:
     - Execute exact Phase 4 fallback: `propose()` (reusing already-computed `copy`!) → `verify()` → `return commit(remaining);`.
  5. **Fused Single-Graph Path:**
     - `uint32_t w = options.draft.width, m = w + 1, pos = drafter.length();`
     - `target.reserve_for_spec(m);`
     - `if (cached_graph_gen != target.graph_generation()) { round_graphs.clear(); cached_graph_gen = target.graph_generation(); }`
     - `uint32_t splits = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u));`
     - Populate `*host_round`:
       - `draft_ids[0] = anchor; std::fill_n(draft_ids + 1, 15, DFlash2Drafter::mask_token);`
       - `copy_count = std::min<uint32_t>(copy.count, std::min<uint32_t>(15, w));`
       - `std::copy_n(copy.tokens.begin(), copy_count, copy_tokens);`
       - `seed = options.sampling.key.seed; request_id = options.sampling.key.request_id; pos = pos; top_p = options.sampling.top_p;`
       - `anchor = anchor; width = w; m = m; split_k = splits; scoring_mode = uint32_t(options.draft.scoring);`
       - `tree_temp = options.draft.tree_temp; ze_beta = options.draft.ze_beta; temperature = options.sampling.temperature;`
       - `top_k = options.sampling.top_k; remaining = remaining;`
     - Lookup `auto &graph = round_graphs[{w, splits}];`
     - If `!graph`: record Stages 0 → 1 → 2 → 3 → 4 → 5a → 5b → 6 into `ZeRecordedGraph` (with `GraphBackend::Auto` → `Regular` capture fallback matching `GlimmerRunner::replay()`).
     - `graph->replay();` (**1 submission, 1 sync!**)
     - Check `host_result->err`:
       - `1`: `throw std::invalid_argument("NaN target logit");`
       - `2`: `throw Error::make(ErrorCode::InvalidConfig, "WideTreePlan", "draft frontier collapsed");`
     - `uint32_t keep = host_result->keep;`
     - `target.publish_spec_round(m, keep);`
     - `drafter.advance_length(keep);`
     - Build `VerifiedPath out` from `host_result` (`emitted`, `path`, `keep`, `eos = host_result->eos != 0`).
     - Update `SuffixCache` if `options.suffix_copy` (exact same `observe()` + `append()` logic as `commit()`).
     - `anchor = out.emitted[keep - 1]; phase = out.eos || remaining == keep ? Phase::Idle : Phase::Draft;`
     - `return out;`

#### Callers to Update
1. [`src/serve/engine_adapter.cpp`](file://~/Projects/custom-engine/src/serve/engine_adapter.cpp#L236-L241): replace `spec->propose(); spec->verify(); auto path = spec->commit(...)` with `auto path = spec->step(req.max_tokens - result.completion_tokens);`.
2. [`apps/verify/phase5.cpp`](file://~/Projects/custom-engine/apps/verify/phase5.cpp#L88-L93): replace 3-call sequence in `Trial::step()` with `auto path = r.step(count - out.size());`.
3. [`apps/verify/main.cpp`](file://~/Projects/custom-engine/apps/verify/main.cpp#L168-L185):
   - Add CLI flag `--split-round` (default `false`).
   - When `!split_round && graph`: call `auto path = runner->step(count - out.size(), &was_bypass);`, record `bypasses += was_bypass; verify += elapsed(step);` (and emit `"fused_round": true, "round_ms": 1000 * (draft + verify + commit) / steps` alongside existing JSON keys).
   - When `split_round || !graph`: run existing 3-phase `propose()` / `verify()` / `commit()` so exact per-phase A/B telemetry stays measurable on the same binary!

---

## 4. Exactness & 5-Gate Kernel Contract Plan

### 4.1 5-Gate Contract for `spec_round.cl` and `dflash2.cl` `_round` Kernels

Extend [`tests/contract/test_dflash2_b70.cpp`](file://~/Projects/custom-engine/tests/contract/test_dflash2_b70.cpp) with full 5-gate coverage for `xpu::spec_round` and all 5 `dflash2.cl` `_round` kernels:

| Gate | Requirement | Specific Tests & Planted Red Controls |
|---|---|---|
| **Gate 1 — Non-Finite Class Parity** | `NaN`, `+Inf`, `-Inf` handling vs FP64 oracle | (1) `dflash_verify_tree` with `NaN` in top-64 (`T=1`) sets `err=1, keep=0, needs_compact=0` and leaves KV/draft rings untouched; (2) `plan[0] == -2` sets `err=2, keep=0` and `dflash_tree_to_step_state` emits safe in-bounds `StepState`; (3) `+Inf`/`-Inf` logits in `dflash_verify_tree` greedy & `T=1`. **Planted control:** removing NaN check fails red. |
| **Gate 2 — Repeatability & Guard Bytes** | 5 runs bit-identical + `0xa5` 256-byte prefix/suffix guard bytes on every buffer | Run 5-iteration poisoned-output `repeat()` on `dflash_tree_to_step_state` (with `copy_count = 0, 2, 8`), `dflash_verify_tree` (`T=0` & `T=1`, `top_p=0.95`), `kv_compact_all` (all 52 layers across BF16/Q8_0/Q4_g64/Q4_gs32 and SWA wrap `pos=2075`), and all 5 `_round` kernels. **Planted control:** corrupting guard byte or mutating input fails red. |
| **Gate 3 — Edge Shapes vs FP64 / CPU Oracle** | Exact bit-for-bit match against CPU references | (1) `dflash_tree_to_step_state` vs CPU `SuffixCache::merge` over `W ∈ {7, 15, 23, 31}`, `copy_count ∈ {0, 1, 2, 8, 15}` (shared prefix = 0, partial, full, duplicate branch); (2) `dflash_verify_tree` vs CPU `verify_tree_exact` across **10,000+ randomized trees**, `T ∈ {0, 0.7, 1.0}`, `top_k ∈ {1, 17, 64}`, `top_p ∈ {0.01, 0.5, 0.95, 1.0}`, `remaining ∈ {1, 2, 7, 32}`, EOS at root/interior/leaf; (3) `kv_compact_all` vs CPU layer-by-layer compaction at `pos ∈ {0, 1, 2075, 2079, 4170}` and `keep ∈ {0, 1, 7, 16}` (contiguous & non-contiguous paths). **Planted control:** using FP32 instead of FP64 in `dflash_verify_tree` or skipping SWA modulo in `kv_compact_all` fails red. |
| **Gate 4 — FP32/FP64 Accumulation Proof** | No precision narrowing / re-association drift | `dflash_verify_tree` nucleus `sum` / `cum` stress test with tightly spaced `1e-6` probabilities around `top_p = 0.95` and cancellation-sensitive Gumbel tie-breaks matching CPU `target_sampling.cpp` bit-for-bit; `dflash_rope_round` / `dflash_bigram_score_round` inherit Gate 4 via shared inlined bodies. **Planted control:** FP32 `exp`/`log` or parallel subgroup reduction of `sum` fails red on boundary case. |
| **Gate 5 — BMG-G31 Hardware Limits** | `ocloc` **0 B spill**, SLM ≤ 128 KiB, explicit GRF audit | `gate5_hardware(xpu::spec_round)` asserts `grf_mode == 128`, `spill_bytes == 0`, `slm_bytes <= 131072` (expected `~1,280 B`); `gate5_hardware(xpu::dflash2)` asserts `grf_mode == 256`, `spill_bytes == 0`. **Planted controls:** synthetic spill / SLM > 128 KiB / invalid GRF fail red. |

### 4.2 End-to-End Graph & Production Isolation Invariants

Extend [`tests/contract/test_graph_b70.cpp`](file://~/Projects/custom-engine/tests/contract/test_graph_b70.cpp) to verify:
1. **1-Submission, 1-Sync, Exact Transfer-Size Audit:** Intercept `zeCommandListAppendMemoryCopy`, `zeCommandListAppendLaunchKernel`, `zeCommandQueueSynchronize`, and `zeEventHostSynchronize` on a synthetic `SpecRunner` round (`GraphBackend::Regular` AND `GraphBackend::Extension`):
   - On steady-state replay (round 2+ in same `(width, split_k)` bucket): **0** new kernel appends, **0** new copy appends, **1** sync call, recorded H2D = `208 B`, recorded D2H = `176 B` (plus 5 internal D2D tap copies).
   - Switching `T=0 → T=1` or `BestFirstTemp → ZE` or `copy_count = 0 → 4` triggers **0** re-recordings!
2. **Invalidation & Boundary Parity:** Compare `SpecRunner::step()` (fused) vs `SpecRunner` (`--no-graph` / split) bit-for-bit across:
   - KV capacity doubling (`4096 → 8192`), SWA ring wrap (`pos = 2075`), `split_k` bucket transition (`256 → 512`), `SessionPool` slot bind/offload/reload, `PrefixCache` restore, and `remaining` clamping on final step.
3. **Zero-Cost Production Isolation (`release` vs `diagnostic`):**
   - All embedded `.zebin` SHA-256 hashes (including `xpu::spec_round` and `xpu::dflash2`) MUST match byte-for-byte between `release` (`CE_ENABLE_TELEMETRY=0`) and `diagnostic` (`CE_ENABLE_TELEMETRY=1`).
   - `trace_production` dispatch/allocation trace matches across presets with `capture_capacity == 0`.
4. **Mandatory Token Exactness Invariant (`36/36` + 4-Domain Suite):**
   - Greedy (`T=0`) AND seeded `T=1` (`top_k=64, top_p=0.95, seed=42`), BOTH `BestFirstTemp` (`T_tree=1.4`) and `ZeroEntropyGumbel` (`β=0.25`), WITH and WITHOUT `--suffix-copy`, across `W ∈ {7, 15, 23}` MUST produce **100% bit-identical `token_sha256`** to serial decoding AND to the unfused Phase 4 `SpecRunner` hashes recorded in [`p4-speculative.md`](file://~/Projects/custom-engine/docs/benchmarks/p4-speculative.md)!

---

## 5. Sequential B70 A/B Benchmark & Acceptance Gate

### 5.1 Pre-Flight Hygiene on `compute-b70` (`<user>@<b70-host>`)

Before running any benchmark:
1. Check GPU contention (`ps aux | grep xe-serve`, `ss -tlnp | grep 8000`, Sysman free VRAM) — never benchmark with `xe-serve` holding VRAM.
2. Build both `release` and `diagnostic` presets cleanly with zero compiler warnings and verify `.zebin` SHA-256 parity + `0 B` spill across all modules (including `spec_round.hpp` at 128 GRF and `dflash2_kernels.hpp` at 256 GRF).

### 5.2 Automated Verification & Regression Gates (Must Pass 100%)

```bash
# 1. Build both presets cleanly (0 warnings, 0 B spill)
cmake --preset release && cmake --build --preset release -j
cmake --preset diagnostic && cmake --build --preset diagnostic -j

# 2. Full B70 CTest suite (19/19 on both presets)
ctest --preset release --output-on-failure
ctest --preset diagnostic --output-on-failure

# 3. 36/36 Speculative Exactness Parity Suite (QAT + EXL3 5.0, W=7/15/23, T=0/1, BF/ZE, copy off/on)
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B
v=build/release/ce-verify
for t in INT4 exl3-5.0bpw; do
    "$v" --check-spec-parity "$m-$t" --drafter "$r/DBlaze-P8" --max-tokens 64
done
# Verify exact SHA-256 match to Phase 4 receipts:
#   QAT  T=0: 3a28ed824991b7bb54edf3367f7e8b10c37ebe2d1e1fa8e75a76416a0023ae4d
#   QAT  T=1: 6b7aa7886812fe39e1575cadf7cfa8c7feee8b05d427c2ea90f413674098ce6a
#   EXL3 T=0: 13ae35fd4f38f66d9a5369d306fa656d6163bbfd0c78b01b56e6bc6626430313
#   EXL3 T=1: 572996a566500f5665b4a71c2b7c29c0aaa6241d815263513c339bbd9e57e67e
```

### 5.3 Sequential A/B Benchmark Protocol (Baseline Split vs. Opt-4 Single-Graph)

Run **sequentially** on an idle B70 (same binary, same resident weights, identical 4-domain prompts from `docs/benchmarks/p4-speculative.json`: arithmetic, C++ code, JSON edit, prose; `max_tokens=256`, `--warmup`, `--kv bf16`, `--seed 42`, `--tree-temp 1.4`, `--top-k 64`, `--top-p 0.95`), alternating **A (baseline `--split-round`)** and **B (Opt-4 fused default)** to cancel thermal drift, and recording full JSON receipts (`gpu_mhz`, `power_w`, `temp_c`, `vram_c`, `peak_vram_bytes`, `round_ms`, `draft_ms`, `verify_ms`, `commit_ms`, `tau`, `tokens_per_s_pooled`, `tokens_per_s_median`, `token_sha256`):

```bash
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B-INT4
d=$r/DBlaze-P8
v=build/release/ce-verify

# Feed identical 4-domain trial matrix (W=23, T=0/1, BF/ZE, copy off/on) to both modes:
#   23 0 0 0 <prompt>
#   23 0 0 1 <prompt>
#   23 1 0 0 <prompt>
#   23 1 1 0 <prompt>
#   23 1 1 1 <prompt>
"$v" --bench-spec "$m" --drafter "$d" --split-round --warmup --kv bf16 \
    --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95 < trials.txt > opt4_baseline_split.jsonl
"$v" --bench-spec "$m" --drafter "$d" --warmup --kv bf16 \
    --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95 < trials.txt > opt4_fused.jsonl

# Repeat for EXL3 5.0 bpw control (W=23, T=0 and T=1, BestFirstTemp, copy off):
"$v" --bench-spec "$r/Muse-Glimmer-1.5-30B-exl3-5.0bpw" --drafter "$d" --split-round --warmup --kv bf16 \
    --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95 < trials_exl3.txt > opt4_exl3_split.jsonl
"$v" --bench-spec "$r/Muse-Glimmer-1.5-30B-exl3-5.0bpw" --drafter "$d" --warmup --kv bf16 \
    --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95 < trials_exl3.txt > opt4_exl3_fused.jsonl
```

### 5.4 Ship / Acceptance Gate

Opt-4 is accepted ONLY when **ALL** of the following pass on `compute-b70`:

1. **Bitwise Exactness:** **36/36** `--check-spec-parity` AND **100%** of 4-domain `opt4_fused.jsonl` / `opt4_exl3_fused.jsonl` `token_sha256` hashes match `opt4_baseline_split.jsonl` and serial Phase 4 receipts bit-for-bit (identical `tau` and `steps` on every trial).
2. **Test & Hardware Gates:** **19/19** CTests green on both `release` and `diagnostic`; `0 B` spill on `spec_round.cl` (128 GRF) and `dflash2.cl` (256 GRF); 100% `.zebin` SHA-256 parity across presets; `trace_production` identical with `capture_capacity == 0`; `test_graph_b70` confirms 1 sync / 208 B H2D / 176 B D2H per steady-state round.
3. **Measured Performance Gain (Clocks & Power Matched):**
   - Per-round wall time (`round_ms` vs baseline `draft_ms + verify_ms + commit_ms`) reduced by **`>= 1.5 ms/round`** on QAT `W=23` (greedy & `T=1`).
   - Pooled decode throughput gain **`>= +3.2%`** on QAT `W=23` (`~144.3 → >= 149.0 tok/s` greedy, `~135.5 → >= 139.8 tok/s` `T=1`) with no regression in peak VRAM (`<= +1 MiB`) or EXL3 5.0 bpw throughput.
4. **Evidence Receipt:** Commit benchmark summary (`docs/benchmarks/opt-4-single-graph-spec.md` + `.json`) recording measured GPU MHz, board W, pkg/VRAM °C, pooled & median tok/s, `round_ms` delta, and `token_sha256`.
