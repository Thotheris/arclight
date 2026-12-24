# Arclight Architecture for Intel Arc Pro B70

> **Status:** Alpha Architecture Specification (v0.2)\
> **Primary Hardware Target:** ASRock Intel Arc Pro B70 Creator 32GB (`8086:e223`, Battlemage `BMG-G31` / Xe2-HPG) on `compute-b70` (`<user>@<b70-host>`)  
> **Initial Model Target:** Meta **Muse Glimmer 1.5 30B** (`meta-models/Muse-Glimmer-1.5-30B`, pure dense 52-layer multimodal Transformer; text-only MVP + DFlash-2 / `DBlaze-P8` wide-tree speculative decoding)  
> **Primary Quantization Targets:** **Official Meta INT4 QAT (`FRAC_Q4_256`, 4.125 bpw)** *(first-class primary)* + **EXL3 (`mul1` default + `mcg`/`3INST`)** *(first-class peer for 5.0–6.0 bpw near-BF16 fidelity & general models)*; **FITQ v1.0/V2** deferred behind the pluggable `ILinearKernel` interface until a trusted first-party converter is built.

---

## 1. Design principles

Arclight runs Muse Glimmer 1.5 30B on a single Intel Arc Pro B70. Its C++20 runtime keeps weights and the active KV cache on the GPU. The main design constraints are memory bandwidth, exact token selection and reproducible execution.

| Component | Design |
|---|---|
| [GPU execution](benchmarks/p4-graphs-dpas-attn.md) | Load Level Zero directly and replay recorded command lists. Build kernels ahead of time with `ocloc` and nGEN. Check each kernel against the five gates in section 7. |
| [Quantized weights](benchmarks/p2-linear-kernels.md) | Preserve Meta INT4 QAT codes and apply the BF16 group-sum correction in the same launch. Select the EXL3 decoder per tensor. FITQ remains deferred pending a trusted first-party converter. |
| [Speculative decoding](benchmarks/p4-speculative.md) | Verify DFlash-2 proposals and copied suffixes against the target model. Greedy output must match serial token IDs. Sampling must preserve the target distribution. |
| [Context management](benchmarks/p5-longctx-prefix.md) | Store local attention in BF16 rings and use rotated `Q4_g64` for compact global KV. Restore shared prefixes from RAM or NVMe and retain only the accepted path after verification. |
| [Serving and diagnostics](benchmarks/p6-final-serve.md) | Keep HTTP serving separate from the inference loop. Compile telemetry out of release builds and verify that production kernels and dispatches match across build presets. |

B-Line informed the INT4 correction and wide-tree verification design. TensorFold informed the Level Zero backend and kernel checks. Mask and Qwunner informed weight repacking and prefix caching.

---

## 2. Target Silicon: Intel Arc Pro B70 (`compute-b70`) Roofline

The [B70 benchmark protocol](benchmarks/p0-roofline.md) explains how Arclight measures memory bandwidth, compute throughput and launch latency. The [measurement results](benchmarks/p0-roofline.json) include the device and timing data.

```text
ASRock Intel Arc Pro B70 Creator 32GB (PCI 8086:e223, Battlemage BMG-G31, Xe2-HPG)
├── Compute:  8 Slices × 4 Xe2-Cores = 32 Xe2-Cores | 256 XVEs (4,096 FP32 lanes, native SIMD16) | 256 XMX (DPAS)
├── Memory:   32 GB GDDR6 (31.253 GiB allocatable L0) | 256-bit @ 19 Gbps = 608.0 GB/s spec / 540.9 GB/s measured | 24 MiB L2 | 128 KiB SLM/Xe-core
├── Engines:  cqg[0] Compute+Copy (CCS/RCS), cqg[1] Dedicated Copy (BCS) | 52 ns hardware timestamps
├── Stack:    xe kernel module, intel-compute-runtime 26.44.40734.8, level-zero-loader 1.34.0 (pinned by driver — do NOT churn to 1.37.0), IGC 2.43.9 (2.44.5 available)
├── Thermal:  275 W board power cap (sustained 16K–32K prefill clocks: 2,317–2,367 MHz; boost: 2,800 MHz)
└── Host:     Ryzen 9 5950X (16C/32T, AVX2/FMA/F16C, cpufreq/boost=0!), 31 GiB RAM, PCIe 4.0 x16 (32 GiB ReBAR), 4 TB 990 EVO Plus
```

### Roofline Ceilings & Regime Map (Measured vs Spec)

| Unit / Precision | Spec Peak @ 2,800 MHz | **Measured Empirical B70** | Measured Ridge @ **540.9 GB/s** | Workload Regime |
|---|---:|---:|---:|---|
| **Memory Bandwidth** | 608.0 GB/s | **540.9 GB/s** | — | Serial decode (`M = 1`) & small verify (`M ≤ 24`) |
| **FP32 Vector (XVE)** | 22.94 TFLOPS | ~19.2 TFLOPS | ~35.5 FLOPs/B | Norms, RoPE, Softmax, Softcap, FWHT |
| **FP16 / BF16 XMX** | 183.50 TFLOPS | **150.8 TFLOPS** | **278.8 FLOPs/B** | EXL3 `mcg`/`3INST`, FlashAttention (`S = K·Qᵀ`) |
| **INT8 XMX (`dpas.s8.*`)** | **367.00 TOPS** | **279.2 TOPS** | **516.2 OPs/B** | **Primary Prefill & Verify Target** (`FRAC_Q4_256` `s8×s4` & EXL3 `mul1` `s8×s8`) |

- **Serial Decode (`M = 1`, `4.125 bpw`, `13.67 GB/tok`):** 100% bandwidth-bound (`AI ≈ 3.88 FLOPs/B`, ceiling `39.5 tok/s` @ `540.9 GB/s`; EXL3 6.0 `27.05 tok/s` ceiling).
- **Wide-Tree Speculative Verification (`M = 16..24`, `W = 15..23`):** At `M = 24` (`W = 23`), `AI = 92.9 OPs/B` — still **`5.6×` below** the `516.2 OPs/B` measured INT8 XMX ridge! Moving `W = 15 → 23` costs only ~5.5% round time while lifting `τ` from `5.81 → 6.58`, targeting **`130–165+ tok/s` sampled** (`185–200+ tok/s` greedy) on Meta INT4 QAT + `DBlaze-P8` (+ ZE & suffix copy), and bringing wide-tree gains directly to EXL3 `4.0–6.0 bpw` as well!
- **Prefill (`M >= 64`, `AI > 500 OPs/B`):** Power-capped XMX compute-bound. INT8×INT4 (`s8 × s4`) and INT8×INT8 (`s8 × s8`) lift the linear ceiling to **`5,266 tok/s`** @ `279.2 TOPS`, targeting **`2,500–3,000 tok/s`** at 4K and **`2,000–2,500 tok/s`** at 32K.

### Direct Level Zero execution

Arclight loads `libze_loader.so.1` with `dlopen` and checks the required entry points before use. The build produces `.zebin` kernels with explicit 128 or 256 GRF modes, a 128 KiB shared local memory limit and a zero-spill requirement for production kernels. Recorded graphs reduce host submissions during decoding. Diagnostic builds can collect GPU timestamps separately from production execution.

> **Hardware & System Quirks Baked Into the Architecture:**
> 1. `zeDeviceGetMemoryProperties` reports `busWidth = 64` bits on BMG-G31; never compute peak BW from `maxBusWidth`.
> 2. Keep system `level-zero-loader 1.34.0-1` (explicitly pinned by `intel-compute-runtime 26.44.40734.8`; `v1.37.0` has zero hot-path gains).
> 3. Host `cpufreq/boost = 0` on the 5950X; keep the decode/verify round 100% device-driven via recorded/mutable command lists and device-resident `StepState` / `TreePlan`.
> 4. Always verify free VRAM (e.g., `xe-serve` on `:8000`) via Sysman + real-heap probe before exclusive benchmarks.

---

## 3. Target Model: Muse Glimmer 1.5 30B Exact Execution Graph

The dimensions below follow the `meta-models/Muse-Glimmer-1.5-30B` safetensors headers. The [Glimmer verification report](benchmarks/p3-runner.md) describes the checks against the CPU reference.

- **Text LM only (vision stack `1.922B` stripped for text MVP):** `27,854,780,928` params (`26.509B` active linear params/tok = `53.02 GFLOPs/tok`).
- **Dimensions:** `num_hidden_layers = 52`, `hidden_size = 6656`, `intermediate_size = 19968` (`3×6656`), `num_attention_heads = 32`, `num_key_value_heads = 2` (**16:1 GQA**), `head_dim = 128` (`q_dim = 4096 != hidden_size`), `vocab_size = 202048` (**untied**, `vocab_size % 64 == 0`), `max_position_embeddings = 1048576` (1M), bias-free.
- **Hybrid 3:1 Attention Schedule:**
  - **39 Local layers** (`l % 4 != 3`): `sliding_window = 2048` ring KV + half-split (`rotate_half` / NeoX) RoPE (`theta = 500000.0`).
  - **13 Global layers** (`l ∈ {3, 7, 11, ..., 51}`): full causal KV + **NoPE** (`rope_theta = 0.0`).
- **Mandatory Exactness Invariants (Zero-Tolerance):**
  1. **Three distinct RMSNorm variants:**
     - **Scaleless** (`eps = 1e-5`, no weight tensor): `embed_norm`, `q_norm`, `k_norm`.
     - **Centered `(1 + w)`** (pre-fold `1.0f + w` in FP32 at load time): `input_layernorm` & `pre_feedforward_layernorm` (**`eps = 1e-5`**), `post_attention_layernorm` & `post_feedforward_layernorm` (**`eps = 1e-8`**).
     - **Standard `w`** (`eps = 1e-5`, **NOT** `1 + w`): final `model.language_model.norm` ONLY.
  2. **`qk_scale_factor = 3.87` on Q only** (post-scaleless QK-norm; combined SDPA scale `3.87 / sqrt(128) = 0.34206291`).
  3. **Gated Attention Output:** `attn_out = attn_out * sigmoid(gate_proj(h_input_norm))` **before** `o_proj`.
  4. **Final Logit Scaling + Softcap (FP32):** `logits = 20.0 * tanh((logits * 0.19611613513818404) / 20.0)` where `0.19611613513818404 = 1 / sqrt(6656 / 256)`.
  5. **Companion DFlash-2 / `DBlaze-P8` Drafter:** 5 non-causal SWA-2048 layers, `n_kv = 8`, `block_size = 16`, grouped conv (`k=2, g=16`), rank-256 bigram selector (`top_k = 16`), taps target outputs at zero-based layers `[1, 13, 25, 37, 49]`, reads **un-normed** `embed_tokens`, and shares the target's full `202,048`-vocab `lm_head`.

---

## 4. Dual First-Class Quantization Engine (`FRAC_Q4_256` + `EXL3`)

Our `ILinearKernel` / `QuantTensor` architecture shares **~80–85%** of Arclight between **Official Meta INT4 QAT (`FRAC_Q4_256`)** and **EXL3 (`mul1` default + `mcg`/`3INST`)**, while reserving clean plug-in slots for first-party **FITQ** once built:

| Stage | **Meta INT4 QAT (`FRAC_Q4_256`, Primary)** | **EXL3 (`mul1`, Peer for 4–6 bpw & general models)** | **FITQ v1.0 / V2 (Deferred Slot)** |
|---|---|---|---|
| **Source Format** | `meta-models/Muse-Glimmer-1.5-30B-INT4` (`weight_packed` u8, `scale` f16, `offset` f16, `4.125 bpw`) | `.safetensors` + `quantization_config.json` (`trellis`, `suh`, `svh`, `mul1`/`mcg`/`3INST`) | `.fitq` container (activated once first-party converter exists) |
| **Input Seam** | **No Hadamard!** Per-`g256` symmetric INT8 `a_q`, `s_act = amax/127`, AND **unquantized** `rs_bf16 = bf16(sum(x))` | `suh` multiply → `H_128` SIMD16 FWHT → A8 (`int8`, `amax/127`, `Σa`), deduped on shared `suh` | `sign_in` → `H_{rot_in}` → A8 |
| **Load-Time Repack** | Byte-exact `q ^ 8` (`s4`) into Xe2 XMX tile slabs (`<=16 MiB` staging) + precomputed `corr_bf16 = bf16((o+8)*s)` + fused `qkvg4` & `mlp_gu4` | Un-`SWAP16` / strip-repack into contiguous 128-col slabs (`<=16 MiB` staging) + mmap eviction | Slab repack (`[N, K]` tiles) |
| **Decode & Verify (`M = 1..32`)** | Single fused `s8 × s4` DPAS/dp4a kernel + **epilogue-fused `corr_bf16 · rs_bf16`** (zero 2nd launch, zero `ng_pad`!) | Register `sub_group_shuffle` trellis decode (`mul1` raw `dp4a_us` / 2-pass residual) + 1-step k-prefetch | `SyAv` / Split `Q2`/`Q3` `dp4a` |
| **Prefill (`M > 32`)** | **nGEN `dpas.s8.s4` (`279.2 TOPS` meas)** with fused `corr` epilogue (`GM=8`, `b3`, `s4`) | **nGEN `dpas.s8.s8` (`279.2 TOPS` meas)** via `mul1` INT8 slice/fused (`dpas.f16` for `mcg`/`3INST`) | Same nGEN `dpas.s8.s8` |
| **Output Seam** | Direct FP32 → post-norm / sigmoid gate / SwiGLU + fused next `g256` quant+rowsum | `H_128` + `svh` fused into `qkvgRotOutRopeKv` and `rotOutSwigluRotIn` | `s_row` + `R_out⁻¹` |

> **Why keep BOTH `FRAC_Q4_256` and `EXL3`?** Meta INT4 QAT gives the highest speed and QAD accuracy at `4.125 bpw` and exact `DBlaze-P8` distribution alignment (`150–190+ tok/s`), while EXL3 gives near-BF16 `5.0–6.0 bpw` quality (`KL = 0.00029` @ 6.0), `2.5–3.5 bpw` compact rungs, and universal non-QAT model support. Our 3-run A/B/C harness will measure exact **BF16 vs Meta INT4 QAT vs EXL3 4.0 / 5.0 / 6.0** quality head-to-head on `compute-b70`.

---

## 5. Wide-Tree Speculative Decoding (`DFlash-2` / `DBlaze-P8` + Suffix Copy + ZE)

The [speculative decoding report](benchmarks/p4-speculative.md) compares drafter checkpoints, tree widths and scoring methods against serial decoding.

1. **One DFlash-2 Engine for All Checkpoints:** Supports Meta stock assistant (`assistant-shark` on disk), **`DBlaze-P8`** (`nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8`), and `DBlaze-P7` through the exact same 5-layer non-causal sliding-window + grouped-conv + rank-256 bigram selector kernels. Shares the target's quantized `202,048`-vocab `lm_head` once per 16-row block (`~4.52 ms` total INT4 draft + head proxy).
2. **Adaptive Wide-Tree Verification (`W = 15, 23`, up to `W = 31`):**
   - `TreePlan` stores up to `M = 32` rows (`W ≤ 31` non-root candidates + 1 anchor): `parent[32]`, `depth[32]`, `anc_mask[32]` (`uint32_t` bitmask including self), `tokens[32]`, `m`.
   - GPU single-workgroup best-first frontier expansion with tunable tree-widening temperature (`T_tree = 1.4` default for `W = 23`), keeping `T_tree` strictly separate from sampling temperature.
   - Zero-scratch, race-free `kv_compact` copies only accepted path slots `pos0 + path[r] → pos0 + r` without ever evicting committed SWA-2048 state for rejected siblings.
   - Single **Level Zero Record/Replay Graph** per `(tree_width, ctx_bucket)` captures the entire round (draft → selector → tree build → 52L verify → fused softcap + top-64 → verify/commit → KV compact).
3. **Exact Lossless Target-Draw Traversal + Zero Entropy Speculation (ZE):**
   - **Baseline:** Exact target-draw traversal (greedy matches serial `token_sha256` bit-for-bit; `T > 0` uses exact target distribution after Muse's FP32 `20*tanh` softcap and sampler truncation).
   - **#1 Training-Free Upgrade (ZE, `arXiv:2612.25280`):** Generate keyed independent uniforms `u(req, pos, vocab_id)` shared between draft tree scoring (`β log(u)/q`, `β = 0.25`) and target Gumbel-max selection (`log p - log(-log u)`). Reported `+8.7%` over matched Verify-16 trees on Muse Glimmer 30B BF16 (`T = 1, k = 64, p = 0.95`) while remaining 100% lossless! *(Exclude relaxed MZE.)*
4. **Adaptive Suffix Copy Lookup (Coding & Tool-Use Multiplier):**
   - Zero-neural-cost host suffix index over prompt + committed session tokens (`≤0.2 ms` budget).
   - High-confidence long matches bypass neural drafting for a 16/32/64-row linear verify; moderate confidence merges a deduplicated copy branch into the DFlash-2 tree; on divergence immediately falls back while keeping DFlash-2 context current.

---

## 6. Memory & Rotated KV Cache Architecture (32 GiB B70 — `2× 512K` & `1× 1M`)

| Budget Item | **Meta INT4 QAT (`4.125 bpw`)** | **EXL3 `4.0 / 5.0 / 6.0 bpw`** | Notes |
|---|---:|---:|---|
| Text LM Weights (52L + `lm_head` + GPU `embed`) | **`13.38 GiB`** | `14.0–15.2 / 18.6 / 21.5 GiB` | Keeping INT4 `embed_tokens` (`~0.69 GB`) on GPU avoids per-step PCIe latency |
| `DBlaze-P8` / DFlash-2 Drafter (INT4) | **`~1.75 GiB`** | `~1.75 GiB` | Shares target `lm_head` & `embed_tokens` |
| 39 Local SWA-2048 KV Rings (BF16) | **`0.078 GiB`** *(fixed!)* | `0.078 GiB` | Constant regardless of context |
| 13 Global NoPE KV @ **128K** (`Q4_g64` rot / `Q4_gs32` / `INT8` / `BF16`) | **`0.46 / 0.51 / 0.88 / 1.62 GiB`** | Same | Elastic doubling from 16K/32K |
| 13 Global NoPE KV @ **1M** (`Q4_g64` rot / `Q4_gs32` / `INT8`) | **`3.69 / 4.14 / 6.76 GiB`** | Same | **Fits `1× 1M`, `2× 512K`, or `4× 256K` on 1× B70!** |
| Static Peak Activation Scratch + Workspaces | **`0.15–0.25 GiB`** | `0.15–0.25 GiB` | Single pre-planned buffer (`scratch.cpp`) |

### KV Cache Formats & SIMD16 Attention
- **Primary Long-Context KV (`Q4_g64` Rotated — adopted from B-Line):** Fixed balanced 128-bit Rademacher sign vector + `H_128 / sqrt(128)` Walsh-Hadamard transform applied to Q, K, V in `qk_prep`, stored as asymmetric `uint4` group-64 (`72 B / token-head` = `3.69 GiB` @ 1M, `-45.5%` vs `INT8`), unrotated inside fused `gate_apply_unrot128`. Also support `BF16`, `INT8`, and Meta's exact `Q4_gs32` for controlled 128K NIAH comparisons.
- **SIMD16 Intra-Lane NeoX RoPE:** On Xe2's native `SIMD16` with `head_dim = 128`, each lane `l ∈ [0..15]` holds 8 dims `{l, l+16, ..., l+112}` → half-split RoPE pairs `l` with `l+64` with **zero shuffles and zero SLM**.
- **Prefill & Verify Attention:** `S = K·Qᵀ` BF16 DPAS FlashAttention-2 with lane-local softmax, `MQ16` shared-KV groups across the 16:1 GQA heads, split-K tail parallelism across all 32 Xe2 cores, and prefix-block fast path (`open = true` skips tree mask checks for committed prefix tiles).
- **Host-RAM Prefix Cache + Tier-2 KV Spill:** Zero-dep BLAKE3-256 prefix snapshots (`0 GiB` VRAM) storing global KV pages + 39 SWA rings + DFlash-2 context rings verbatim (`ndiff = 0`), plus optional NVMe spill.

---

## 7. System Module Layout & Zero-Cost Observability

Shallow Branch-B C++20 module tree (no monolithic `runtime.cpp`; see [ARCHITECTURE.md](ARCHITECTURE.md) v0.1 structure with added `src/quant/qat_backend.{h,cpp}`, `src/kernels/opencl/qat_gemv.cl`, `src/kernels/ngen/qat_s8s4_gemm.cpp`, and `src/model/suffix_cache.{h,cpp}`).

### fMRI-Inspired Observability & 5-Gate Kernel Contract
- **`release` (`CE_ENABLE_TELEMETRY=0`) vs `diagnostic` (`CE_ENABLE_TELEMETRY=1`):** Production binaries contain zero probe arguments, branches, atomics, timestamps, or listener checks — enforced by automated `.zebin`/dispatch parity tests.
- **3-Run A/B/C First-Fault Localization & Quality Shootout (`arclight-verify`):**
  - **Run A:** Streamed on-disk BF16 Muse Glimmer 1.5 (`56G`).
  - **Run B:** Independent CPU/FP64 reference decode of the exact `FRAC_Q4_256` or `EXL3` artifact.
  - **Run C:** Live Intel B70 Level Zero kernels.
  - Directly answers **Meta INT4 QAT vs EXL3 4.0 / 5.0 / 6.0 vs BF16** on held-out NLL, full-vocab KL, task accuracy, and **frozen BF16 Autobrane** conceptual drift (`Δij`, `mNN@25`, centered CKA across `[14, 15, 19, 51]` + full-layer sweeps).
- **5-Gate Kernel Contract (Mandatory on Every Xe2 Kernel):**
  1. Non-finite class parity (`NaN`, `±Inf`) + planted control.
  2. Repeatability (5 runs bit-identical) & non-aliasing guard bytes + planted controls.
  3. Edge shapes vs FP64 oracle / bit-accurate **`xe2_dpas.hpp`** (+ 18 planted DPAS controls).
  4. FP32 accumulation cancellation proof (`~2^20`) + planted FP16-acc control.
  5. BMG-G31 hardware limits (`ocloc` **0 B spill**, SLM ≤ 128 KiB, explicit `128`/`256` GRF audit).
