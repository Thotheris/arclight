# Arclight Implementation Plan for Intel Arc Pro B70

> **Revision:** v0.2 (2026-12-21 — Prioritizes Official Meta INT4 QAT + Wide-Tree DFlash-2 / `DBlaze-P8` alongside EXL3; defers FITQ until first-party converter exists; drops FITQ V2 from active scope)  
> **Architect:** Gemini Neon (Chief Architect)  
> **Execution Workers:** `antigravity/gemini-helium` (implementation, kernels, benchmarks, tests) + `codex/gpt-6.3-astra` (High, deep reviews, drafter & numerical audits)  
> **Target Host:** `<user>@<b70-host>` (`compute-b70`, ASRock Intel Arc Pro B70 32GB, Level Zero `1.34.0` pinned to `intel-compute-runtime 26.44.40734.8`, `ocloc`, IGC `2.43.9`, `gcc 16.2`, `cmake 4.5`, `ninja 1.13`)  
> **Measured B70 Hardware Ceilings:** `540.9 GB/s` GDDR6 | `150.8 TFLOPS` BF16 XMX | `279.2 TOPS` INT8 XMX

---

## Execution Rules for Autonomous Iterations

1. **Every phase ends with a hard, automated verification gate** on `compute-b70` before the next phase starts.
2. **Never benchmark while `xe-serve` (or another GPU job) holds VRAM** without checking free VRAM first; emit canonical JSON receipts (`GPU clock MHz`, `power W`, `temp °C`, `driver/IGC`, `token_sha256`, pooled & median tok/s).
3. **Zero-spill gate:** Every production `ocloc` / `nGEN` kernel binary must report `0 B` register spill unless explicitly exempted with A/B evidence.
4. **Row-invariant & lossless determinism:** `chunked == unchunked`, `resumed == cold`, and greedy `drafted == serial` must match exact `token_sha256`; sampled (`T > 0`) verification uses exact target-draw traversal / shared-uniform ZE (zero relaxed verification).
5. **Production zero-cost gate:** `release` and `diagnostic (plan=Production)` must emit identical kernel binaries and dispatch sequences.
6. **Loader stability:** Keep `compute-b70`'s `level-zero-loader 1.34.0` (exact pin of `intel-compute-runtime 26.44.40734.8`; zero hot-path gains in `v1.37.0`).

---

## Phase 0 — Repository Scaffold, Level Zero Bring-Up & Roofline Pinning

**Goal:** Buildable C++20/CMake project, `dlopen` Level Zero runtime, `ocloc` 0-spill build integration, 5-Gate Contract harness, and empirical B70 `s8×s4` / `s8×s8` / bandwidth baselines.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P0.1** | *(Done — update contracts in P0.1b)* `CMakeLists.txt`, `CMakePresets.json`, `include/ce/{status,model_config,quant_backend,telemetry}.hpp` (adding `QuantFormat::FRAC_Q4_256`, `ComputeDomain::A8_W4_XMX`, wide-tree `TreePlan` up to `M=32`), `arclight-inspect`, `test_contracts` | `gemini-helium` | `release` & `diagnostic` build 0 warnings, `ctest` 100% pass |
| **P0.2** | `src/xpu/ze_loader.{h,cpp}` (`dlopen` + fail-closed symbols), `src/xpu/ze_device.{h,cpp}` (`cqg[0]`/`cqg[1]` + counter events), `src/xpu/ze_memory.{h,cpp}`, `src/core/budget.{h,cpp}`, live `arclight-inspect`, `scripts/remote-b70.sh` | `gemini-helium` | `arclight-inspect` enumerates BMG-G31 live on `compute-b70` (32 Xe2 cores, 128 KiB SLM, 63 L0 extensions, Sysman free VRAM + real-heap probe) |
| **P0.3** | `ocloc` CMake AOT macro (`-device bmg_g31` + 0-spill parser + embed) + `src/xpu/xe2_dpas.hpp` (bit-accurate Xe2 DPAS model + 18 planted faults) + 5-Gate Contract harness (`tests/contract/`) | `gemini-helium` | All 5 gates pass on smoke kernel; all planted controls (incl. all 18 DPAS faults) **fail red** on `compute-b70` |
| **P0.4** | `apps/bench/microbench.cpp` (`arclight-bench --micro`): streaming GDDR6 BW (LSC cache-hint sweep), `dp4a`, `dpas.s8.s4` vs `dpas.s8.s8` vs `dpas.f16` across `M ∈ {1, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33, 64, 512}`, L0 immediate vs record/replay latency | `gemini-helium` | Confirm empirical `~540 GB/s`, `~279 TOPS` INT8, exact `M=16..32` XMX tiling cliff-free behavior, saved to `docs/benchmarks/p0-roofline.json` |

---

## Phase 1 — Checkpoint Loaders, CPU Oracles & Tokenizer (`FRAC_Q4_256` + `EXL3` + `BF16`)

**Goal:** Fail-closed loaders for **Official Meta INT4 QAT (`FRAC_Q4_256`)**, **EXL3**, **BF16**, and **DFlash-2 / `DBlaze-P8`**, independent CPU/FP64 reference decoders (Run B), and exact ByteLevel BPE tokenizer.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P1.1** | `src/core/safetensors.{h,cpp}` (~160 LOC mmap + `MADV_DONTNEED`), `src/core/manifest.{h,cpp}`, `src/core/qat_reader.{h,cpp}` (`meta-models/Muse-Glimmer-1.5-30B-INT4` `FRAC_Q4_256`, verifying `low_nibble_even_col`, `gs=256`, `scale`/`offset`, `qat_quantization_spec.json`), `src/core/exl3_reader.{h,cpp}` (per-tensor `bits`/half-bit/`mul1`/`mcg`/`3INST`/`suh`/`svh`) | `gemini-helium` | `arclight-inspect` parses on-disk `BF16`, `exl3-4.0bpw`, `exl3-5.0bpw`, `assistant-shark`, and Meta `INT4` + `DBlaze-P8` (once downloaded) with byte-exact census |
| **P1.2** | `src/quant/ref_cpu.{h,cpp}`: bit-exact independent CPU/FP64 reference decoders for `FRAC_Q4_256` (`(q+o)*s` AND exact algebraic split `((q-8)+(o+8))*s`), `EXL3` (`mul1`/`mcg`/`3INST` + half-bits `1.5/2.5/3.5`), and `BF16` | `gemini-helium` | Algebraic split matches naive `(q+o)*s` to FP32 tolerance; EXL3 reference matches ExLlamaV3 vectors bit-exact |
| **P1.3** | `src/text/tokenizer.{h,cpp}` (ByteLevel BPE, `202,048` vocab, Llama-3/4 regex) + `src/text/chat_template.{h,cpp}` (`to=self`/`to=user`, `<atem:function_calls>`, `Reasoning strength: {8|32|256|512}`) | `gemini-helium` | 100% token-ID parity vs HuggingFace `tokenizer.json` across 50 diverse prompts (code, tools, unicode, special tokens, escaping) |

---

## Phase 2 — First-Class Linear Kernels: Official Meta INT4 QAT (`FRAC_Q4_256`) + Shared `EXL3`

**Goal:** Build our fastest `FRAC_Q4_256` `s8 × s4` kernels first (fusing the `(o+8)·s · rs_bf16` correction directly into a single kernel — beating B-Line's two-launch oneDNN split!), then wire `EXL3 mul1` onto the shared INT8 XMX backbone.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P2.1** | `src/kernels/opencl/repack.cl` + `src/xpu/ze_memory.cpp`: bounded `<=16 MiB` load-time GPU repacker into 1 GiB 256B-aligned slabs + immediate mmap eviction: (a) `FRAC_Q4_256` byte-exact `q ^ 8` (`s4`) + fused `qkvg4` / `mlp_gu4` + precomputed `corr_bf16`, (b) `EXL3` un-`SWAP16` 128-col strips | `gemini-helium` | Repacked tensors match Run B CPU decode bit-identically; host RSS drops immediately after load |
| **P2.2** | `src/kernels/opencl/qat_gemv.cl` + `src/quant/qat_backend.{h,cpp}`: fused `FRAC_Q4_256` `M = 1..32` kernel (`s8 × s4` DPAS/dp4a + **epilogue-fused `(o+8)·s · rs_bf16`**) + fused producer `g256` quant+`rs_bf16` epilogues (zero `ng_pad`, zero 2nd launch!) | `gemini-helium` | Passes 5-Gate Contract vs Run B; reaches **≥85% of `540.9 GB/s`** at `M=1` (`~34–36+ tok/s` serial ceiling math) and **zero cliff** across `M = 1..32` |
| **P2.3** | Build-time **nGEN** `src/kernels/ngen/qat_s8s4_gemm.cpp` (`GM=8` L2 packet grid, `block_2d`, `b3` B-rot, `s4` det K-slice, `cr0 \|= 0x14C0`, `dpas.s8.s4` + fused `corr` epilogue) | `gemini-helium` | 0 B spill; bit-accurate vs `xe2_dpas.hpp`; standalone GEMM sustains **≥180–220 TOPS** at 275 W cap |
| **P2.4** | `src/kernels/opencl/fwht_a8.cl` (shared SIMD16 `H_128`) + `src/kernels/opencl/exl3_gemv.cl` (`mul1` raw `dp4a_us` / 2-pass residual + `mcg`/`3INST`, `M = 1..32`) + `src/kernels/ngen/int8_dpas_gemm.cpp` (`dpas.s8.s8` for EXL3 `mul1` prefill) | `gemini-helium` | Passes 5-Gate Contract on real on-disk `exl3-4.0bpw` & `5.0bpw` tensors; `M=1` ≥82% BW and cliff-free `M=1..24` |

---

## Phase 3 — Muse Glimmer 1.5 Forward Pass MVP + A/B/C Quality Shootout (`BF16` vs `QAT` vs `EXL3`)

**Goal:** Full end-to-end text generation on `compute-b70` for both **Meta INT4 QAT** and **EXL3 4.0/5.0**, and execute the **decisive BF16 quality shootout** before locking long-term defaults.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P3.1** | `src/kernels/opencl/glimmer_seams.cl` (all 3 RMSNorm variants, QAT fused `pair_norm+prequant` / `gate+unrot128+prequant` / `swiglu+prequant`, EXL3's 3 fused Hadamard seams) + `src/kernels/opencl/lm_head.cl` (scale `0.19611613513818404` + `20*tanh` + on-device argmax/top-64) | `gemini-helium` | 5-Gate Contract passes; fused seams match unfused baseline to 0-ULP / calibrated FP32 bound |
| **P3.2** | `src/model/kv_cache.{h,cpp}` (39× fixed 2,048-tok BF16 SWA rings + 13× elastic Global NoPE supporting **BF16, INT8, `Q4_g64` `H_128·D` rotated, and Meta `Q4_gs32`**) + `src/kernels/opencl/glimmer_attn.cl` (16:1 GQA, SIMD16 intra-lane NeoX RoPE, `qk_scale_factor=3.87`, sigmoid gate, `S = K·Qᵀ` DPAS FA2 + split-K tail parallelism + 32-bit `tree_ancm` mask support) | `gemini-helium` | Exact match vs FP32 reference across `T ∈ {1, 2047, 2048, 2049, 4097, 32768}` (incl. SWA wrap, NoPE global, tree mask `W=15/23`, and `kv_compact`) |
| **P3.3** | `src/model/glimmer_weights.{h,cpp}`, `src/core/scratch.{h,cpp}`, `src/model/glimmer_runner.{h,cpp}`, `src/telemetry/replay_abc.{h,cpp}`, `apps/verify/main.cpp` (`arclight-verify`) | `gemini-helium` | **A/B/C Exactness Gate:** Run C vs Run B exact per-layer parity + KL ≈ 0 for both `FRAC_Q4_256` and `EXL3`; planted faults localized to exact first op |
| **P3.4** | **Decisive Quality Shootout + Audit:** Run matched prompts (coding, math, prose, tool calling, 128K NIAH) comparing **Run A (on-disk BF16)** vs **Meta INT4 QAT** vs **EXL3 4.0 / 5.0 / 6.0**, and **`Q4_g64` rotated KV vs `Q4_gs32` KV**; full code & zero-cost build audit | `gemini-helium` (runs) + `codex/gpt-6.3-astra` High (audit) | Published shootout receipt in `docs/benchmarks/p3-quality-shootout.json`; `release` vs `diagnostic(Production)` `.zebin`/dispatch parity confirmed |

---

## Phase 4 — Level Zero Graphs, Wide-Tree Speculative Decoding (`DFlash-2` / `DBlaze-P8`) & Suffix Copy

**Goal:** Unlock B-Line-class and beyond single-B70 decode throughput (**`130–165+ tok/s` sampled, `185–200+ tok/s` greedy**) across both **Meta INT4 QAT** and **EXL3**!

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P4.1** | `src/xpu/ze_graph.{h,cpp}` (`ZE_extension_record_replay_graph` + mutable command lists + device-resident `StepState` + startup warmup across `M ∈ {1..w_max, 16, 24}`) | `gemini-helium` | Zero host sync per layer; `token_sha256` bit-identical to non-graph run; 4K prefill **2,500–3,000 tok/s**, 32K prefill **2,000–2,500 tok/s** on Meta INT4 QAT |
| **P4.2** | `src/model/dflash2.{h,cpp}` + `src/kernels/opencl/dflash2.cl`: load Meta stock (`assistant-shark`), **`DBlaze-P8`**, and `DBlaze-P7` (INT4 weights, shared target `202,048` `lm_head`, un-normed `embed_tokens`, taps `[1, 13, 25, 37, 49]`, GPU single-WG best-first wide-tree builder `W = 7, 15, 23, 31` with `T_tree = 1.4`, race-free `kv_compact`, single-graph round capture) | `gemini-helium` | Greedy `drafted == serial` exact `token_sha256` across all widths; reproduce/beat B-Line's **154.5–165.4 tok/s** GSM8K sampled (**130+ tok/s** mixed domains) on 1× B70 AND measure wide-tree uplift on **EXL3 4.0/5.0/6.0**! |
| **P4.3** | **Zero Entropy Speculation (ZE)** (`arXiv:2612.25280`, shared keyed Gumbel-max uniforms `u`, `β = 0.25` tree scoring, strict target-draw traversal) + `src/model/suffix_cache.{h,cpp}` (**Adaptive Suffix Copy Lookup** for coding edits & tool schemas) | `gemini-helium` | Verified exact lossless distribution vs serial sampler; interleaved A/B confirms net tok/s lift on sampled math/mixed (ZE) and coding/edits (copy lookup) |

---

## Phase 5 — Long-Context (`2× 512K` / `4× 256K` / `1× 1M`) & BLAKE3 Prefix Caching

**Goal:** Preserve ultra-long-context concurrency alongside peak short/medium-context decode speed.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P5.1** | `src/core/blake3.{h,cpp}` + `src/model/prefix_cache.{h,cpp}`: host-RAM prefix cache (`0 GiB` VRAM) storing global KV pages + 39 SWA rings + DFlash-2 context rings verbatim (`ndiff = 0`), plus optional NVMe Tier-2 KV spill | `gemini-helium` | `resumed == cold` exact `token_sha256`; 14K–45K repeat TTFT drops **≥25–50×** |
| **P5.2** | Multi-session qualification & elastic memory verification for **`1× 1M`**, **`2× 512K`**, and **`4× 256K`** with rotated `Q4_g64` KV + DFlash-2 wide-tree + prefix cache | `gemini-helium` | Zero OOM, zero KV corruption, clean `token_sha256` across concurrent slots on 1× 32 GB B70 |

---

## Phase 6 — fMRI Observability, Frozen BF16 Autobrane & Production Serving

**Goal:** Ship the complete `arclight-serve` production server and zero-cost `diagnostic` fMRI observability suite.

| Task ID | Deliverable | Assigned Worker | Verification Gate |
|---|---|---|---|
| **P6.1** | `src/telemetry/autobrane.{h,cpp}` (frozen BF16 bank across `0..51`, native `Δij`, `mNN@25`, CKA, effective rank) + `src/telemetry/tap_recorder.{h,cpp}` (bounded device ring → `cqg[1]` BCS DMA → `AF_UNIX` `ITAP`/`ITOK`, drop-on-full, preset `[14, 15, 19, 51]`) | `gemini-helium` + `codex/gpt-6.3-astra` High (review) | Stalled viewer causes **0 ms** decode stall; `release` vs `diagnostic(Production)` binary parity stays green |
| **P6.2** | `apps/serve/main.cpp` (`arclight-serve`): OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), `/v1/decisions`, `/v1/load` & `/v1/unload` (0 B VRAM standby), asymmetric Entropy–Varentropy dynamic temperature | `gemini-helium` | Full API + `<atem:function_calls>` tool-call + `Reasoning strength` conformance; 0 B VRAM after `/v1/unload` |
| **P6.3** | Final comparative benchmark suite (`arclight-bench`) vs `xe-serve` and `B-Line` across matched prompts (coding, math, prose, chat, tools, 4K–512K) | `gemini-helium` | Published canonical JSON receipts in `docs/benchmarks/` |

---

## Deferred Backlog (Activated Only When Triggered)

- **FITQ v1.0 Backend (`src/core/fitq_reader.*`, `src/quant/fitq_backend.*`, `fitq_gemv.cl`):** Activated once a trusted first-party FITQ converter is built (plugs directly into `ILinearKernel` + shared `fwht_a8` / `dpas.s8.s8`).
- **FITQ V2 Plugin (`QuantFormat::FITQ_V2`):** Deferred indefinitely until upstream spec & first-party converter stabilize.
- **Custom Drafter Adaptation:** Only if Phase 4 acceptance diagnostics show a clear recall/selector gap justifying a lightweight 10–50M LoRA adapter or Wavefront/DSpine prototype on quantization-matched traces.

---

## Engineering Targets (Single Intel Arc Pro B70, Muse Glimmer 1.5 30B)

| Metric | Target | Primary Configuration |
|---|---:|---|
| **Short-context sampled decode (GSM8K)** | **`130–165+ tok/s`** | Meta INT4 QAT (`FRAC_Q4_256`) + `DBlaze-P8` + Wide Tree (`W = 23`) + ZE |
| **Mixed-domain sampled decode** | **`100–135+ tok/s`** | Meta INT4 QAT + `DBlaze-P8` (`W = 15..23`) + ZE + Adaptive Suffix Copy |
| **High-precision EXL3 5.0/6.0 wide-tree decode** | **`85–120+ tok/s`** | EXL3 `mul1` + `DBlaze-P8` + Wide Tree (`W = 15..23`) |
| **4K / 32K Cold Prefill** | **`2,500–3,000` / `2,000–2,500 tok/s`** | nGEN fused `dpas.s8.s4` + `S=K·Qᵀ` DPAS FA2 |
| **Long-Context Concurrency** | **`1× 1M` / `2× 512K` / `4× 256K`** | `H_128 · D` rotated `Q4_g64` Global KV (`3.69 GiB` @ 1M) + Host Prefix Cache |
| **Quality Gate** | **Matched BF16 A/B/C** | Full-vocab KL, held-out NLL, 128K NIAH, and Frozen BF16 Autobrane |
