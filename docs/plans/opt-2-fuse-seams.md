# Opt-2: Fusing & Vectorizing the 104 Norm / Residual / Prequant Seam Launches

**Target GPU:** Intel Arc Pro B70 (`BMG-G31`, PCI `0xe223`, 32 Xe2-cores / 256 XVEs, 24 MiB L2, 128 KiB SLM/Xe2-core, 604 GB/s measured streaming BW, 2800 MHz, 0.583 µs graph launch latency).  
**Target Model:** Meta Muse Glimmer 1.5 30B (`H = 6656`, `Q = 4096`, `KV = 256`, `FF = 19968`, `V = 202048`, 52 layers) — Meta INT4 QAT (`FRAC_Q4_256`, primary) and EXL3 (peer).  
**Expected Gain:** `-2.4 to -2.9 ms/step` on QAT `M=1` decode (`34.7 → 37.5–38.5 tok/s`, `+8–11%`; acceptance floor `36.5+ tok/s`), `-2.5 to -3.5 ms/step` on `M=24` W23 verify (`144.3 / 135.5 → 152–156 / 142–146 tok/s`), and `-1.9 to -2.0 ms/step` on EXL3 4.0/5.0 decode (`+4.5%`).

---

## 1. Exact Bottleneck Audit (Every Launch & Every Byte)

### 1.1 Per-Step Launch Map (`M = 1..32`, 52 Layers)

Measured from `docs/benchmarks/p4-qat-vs-exl3-shootout.json` (`pos = 157`, instrumented regular-list replay):

#### Meta INT4 QAT (`786` launches/step, `29.546 ms` profiled / `28.83 ms` uninstrumented = `34.69 tok/s`)

| Stage / Kernel | Launches / Step | Total ms | µs / Launch | Grid @ `M=1` | WG | SLM / WG | Issue |
|---|---:|---:|---:|---|---:|---:|---|
| `embed_gather_qat_g256` | 1 | 0.010 | 9.88 | `{1,1,1}` | 256 | 26,688 B | 1 WG scalar, 26.6 KiB SLM array |
| `rmsnorm_weighted` (L0 `input_ln`) | 1 | 0.013 | 13.21 | `{1,1,1}` | 256 | 64 B | 1 WG scalar; writes BF16 re-read by `qat_quant_g256` |
| **`post_norm_res_pre_norm`** (52 attn + 52 ffn) | **104** | **2.541** | **24.44** | **`{1,1,1}`** | **256** | **26,752 B** | **#1 bottleneck (8.6% of step; 2.28× all attention!)** |
| **`qat_quant_g256`** (`qkvg`, `o`, `gu`, `down`, `lm_head`) | **209** | **0.830** | **3.97** | `{4..10,1,1}` | 128 | 0 B | **209 redundant launches** re-reading BF16 just written by seams! |
| `attn_gate_apply` (52×) | 52 | 0.118 | 2.28 | `{2,1,1}` | 256 | 0 B | Writes BF16 `gated[M, 4096]`, immediately re-read by `qat_quant_g256` |
| `swiglu_bf16` (52×) | 52 | 0.130 | 2.50 | `{39,1,1}` | 64 | 0 B | Writes BF16 `down[M, 19968]`, immediately re-read by `qat_quant_g256` |
| `qat_linear_s8s4_T` (52×4 + `lm_head`) | 209 | 23.717 | 113.48 | `{N/32,1,1}` | 32 | 0 B | Linear compute (out of scope for Opt-2) |
| Attention (`qk_norm_rope_kv_store` + `splitkv` + `merge`) | 156 | 1.115 | 7.15 | multi-WG | — | — | Untouched |
| Head (`logit_softcap_topk64` + `merge`) | 2 | 0.068 | 33.95 | multi-WG | — | — | Untouched |
| **Total QAT Seams + QAT Prequant** | **419** | **3.642** | — | — | — | **80,000 B** (module max) | **12.3% of total decode time (`3.642 ms` + ~`0.2 ms` gap)** |

#### EXL3 4.0 (`2,036` launches/step, `46.413 ms` profiled)

| Stage / Kernel | Launches / Step | Total ms | µs / Launch | Notes |
|---|---:|---:|---:|---|
| `post_norm_res_pre_norm` | **104** | **2.494** | **23.98** | **Identical bottleneck; automatically fixed by Opt-2** |
| `embed_gather_bf16` + `rmsnorm_weighted` | 2 | 0.026 | 13.15 | Automatically accelerated by Opt-2 |
| `attn_gate_apply` + `swiglu_bf16` | 104 | 0.241 | 2.32 | Already multi-WG vectorized |
| `fwht128_in_suh_a8` / `pack_a8` / `exl3_b4_1` / `fwht128_out_svh` | 1,668 | 37.951 | — | Each of 8 linears has distinct `suh` (417 launches); deferred to separate EXL3 follow-up |

### 1.2 Root-Cause Diagnosis: Why `post_norm_res_pre_norm` Takes `24.44 µs/launch`

Data touched per row at `M = 1` (`H = 6656`) is only **`~119.8 KiB`**:
- Read `x` FP32 (`26.6 KiB`, L2 hit from preceding `o_proj`/`down_proj`)
- Read + write `res` BF16 (`2 × 13.3 KiB`, **VRAM miss**: `o_proj` = 13.6 MiB and `down_proj` = 66.5 MiB thrash the 24 MiB L2!)
- Read `post_w` FP32 (`26.6 KiB`, **VRAM miss**: last read 52 layers ago)
- Read `pre_w` FP32 (`26.6 KiB`, **VRAM miss**: last read 52 layers ago)
- Write `out` BF16 (`13.3 KiB`)

At 604 GB/s GPU bandwidth, 120 KiB is `0.20 µs`, and graph launch latency is only `0.583 µs`. It takes **`24.44 µs` (`~68,400` cycles at 2.8 GHz)** because of **five compounding hardware flaws** in `src/kernels/opencl/glimmer_seams.cl`:

1. **Occupancy Collapse at Small `M` (`1/32` Xe2 cores + `25%` XVE occupancy on that 1 core):**
   - `grid = {M, 1, 1}`, `WG = 256` (16 SIMD16 subgroups). At `M = 1`, **31 of 32 Xe2 cores sit idle**, AND on the single active Xe2 core (8 XVEs × 8 HW threads/XVE = 64 threads in 128-GRF mode), 16 subgroups occupy only **2 threads/XVE (25%)** — far too few in-flight requests to hide GDDR6 latency.
   - Empirical proof from the same B70 trace: `swiglu_bf16` touches **200 KiB** (1.67× more bytes than `post_norm`), runs 39 WGs × `vload8`/`vstore8`, and finishes in **`2.50 µs` (9.8× faster!)**.
2. **Three Serialized Cold-VRAM Load Chains Across Two Barriers:**
   - Loop 1 loads `x` → **Barrier 1** → Loop 2 only *then* begins fetching cold `res` and `post_w` → **Barrier 2** → Loop 3 only *then* begins fetching cold `pre_w`! Neither `res`, `post_w`, nor `pre_w` depends on `inv_rms(x)`, yet their DRAM latencies are paid strictly back-to-back.
3. **Scalar Strided Loops (`j += 256`, 26 iterations × 4 passes) + Unnecessary `26.6 KiB` SLM Round-Trips:**
   - Each subgroup issues `26` scalar `float`/`ushort` loads (`ushort` loads touch only `32 B` = 50% of a 64 B cache line!) across 4 loops: `104` global loads + `52` global stores + **`156` SLM loads/stores** (`v[6656]` read/written **6 times**, including a completely dead SLM store+load between loops 3 and 4 with no barrier!) = **`4,992` LSC messages** funnelled through 1 Xe2 core.
4. **Module-Wide `80,000 B` SLM Footprint:**
   - `rot_out_swiglu_rot_in_a8` allocates `local float v[19968]` + `tmp[32]` = **`80,000 B` SLM**, and `embed_gather_*` / `post_norm_*` allocate `local float v[6656]` = **`26,624 B` SLM**, capping multi-WG residency per Xe2-core (128 KiB SLM/core) at `M = 16..1024`.
5. **Unwired Fused QAT Prequant & Broken `pack8` Scatter:**
   - `glimmer_runner.cpp` **never calls** `post_norm_res_pre_norm_qat`, `attn_gate_qat_prequant`, or `swiglu_qat_prequant`, causing **209 separate `qat_quant_g256` launches** (`0.830 ms` + `~0.15–0.20 ms` launch/fence gap + `186.4 MB` wasted BF16 write/read at `M=24`).
   - Additionally, the existing `glimmer_seams.cl` QAT prequant prototypes have **three bugs** that prevented wiring:
     1. `attn_gate_qat_prequant` and `swiglu_qat_prequant` lack a `uint pitch` parameter (corrupting `M > 1` rows on stacked QAT `qkvg` pitch `8704` and `gate_up` pitch `39936`).
     2. `pack8()` uses `col = g*256 + LANE*8`, giving a **64-byte stride between lanes** (16-way scatter!) and issuing **56 scattered 2-byte zero-padding stores/lane at `M = 1`** instead of coalesced `short8` stores.
     3. They quantize unrounded FP32 instead of BF16-canonical values, which would diverge from `GlimmerReference` (`QatMode::A8Bf16`) by `~1e-3` rel-L2 and break `test_runner_b70.cpp`'s `rel_l2 < 2.e-6` gate.

### 1.3 Occupancy Architecture Tradeoff: Single-WG `WG = 416` vs Multi-WG Split-H

| Axis | **Selected: Single-WG `WG = 416` (26 subgroups, 0 array SLM, hoisted `vload2`, fused QAT)** | Rejected: Multi-WG Split-H (3 launches × 26 WGs) |
|---|---|---|
| Launches / seam (total) | **1** (`104` total) | 3 (`312` total; +208 in-order PIPE_CONTROL fences ≈ +2.5–3.5 µs/seam) |
| Global memory traffic / row | **1× read** `x, res, post_w, pre_w`; **1× write** `res, packed` | **2× read** `x, res` + global `s1[M,26], s2[M,26]` R/W |
| SLM per WG | **`208 B`** (`local float tmp[52]`, `< 0.25 KiB`) | `0 B` |
| Active Xe2 cores @ `M=1` / `M=24` / `M=32` | 1 (26 sg, 41% XVE occ) / **24** (75%) / **32** (100%) | 26 / 32 / 32 |
| QAT 256-group alignment | **Exact 1:1** (`26 × 256 = 6656`; 0 extra barrier for QAT quant!) | Needs 3rd launch + global reads |
| Row-invariance (`M=1 ≡ M=3 ≡ M=24 ≡ M=1024`) | **100% identical reduction tree across all `M`** (passes `--check-chunk-parity` & `decode parity` bit-for-bit) | Either slows `M=24`/prefill with 3 launches or breaks chunk parity |
| Extra scratch buffers | **None (`0 B`)** | Needs `s1`, `s2` scratch ranges |
| Projected latency @ `M=1` / `M=24` | **`~4.0–5.5 µs`** (`0.42–0.57 ms` / 104) / **`~6.0–8.5 µs`** | `~6.0–7.5 µs` / `~11–15 µs` |

**Why `WG = 416` (`26 × 16`) wins decisively:**
- `H = 6656 = 26 × 256` maps **1 SIMD16 subgroup = 1 QAT group of 256 elements** (`16` elements = `8 × float2` per lane).
- **Zero `v[H]` SLM array:** all 16 elements per lane stay in registers (`16` GRFs), reducing `glimmer_seams` max SLM from **`80,000 B` → `208 B`** (after also removing `v[H]` / `v[FF]` from `embed_gather_*`, `norm_rot_in_a8`, and `rot_out_swiglu_rot_in_a8`).
- **Hoisted coalesced `vload2 × 8`:** Every `vload2` of `float` loads `128 B` (2 full 64 B cache lines) and every `vload2` of `ushort` loads `64 B` (1 exact 64 B cache line). Issuing `res` + `post_w` loads before Barrier 1 and `pre_w` loads before Barrier 2 overlaps cold GDDR6 fetches with both barriers. Peak register pressure is `~52` GRFs (`< 128` GRFs, **0 B spill**).
- **Zero barrier for QAT quantization:** Subgroup `sg` already holds all 256 elements of group `sg` in registers; `sub_group_reduce_max` / `sub_group_reduce_add` complete purely in registers.
- **Coalesced `short8` store at `M = 1`:** Using `qat_quant_g256`'s exact `(i * 16 + LANE) * 2` pair order writes **8 coalesced 256-byte `short8` stores** (1 UGM `d32x4` message per `i`, zeroing padding rows `1..7` in the same transaction!) instead of 64 scattered 2-byte stores.

---

## 2. Muse Glimmer 1.5 Exactness & Telemetry Invariants (Zero Regression)

Every invariant below is **mandatory**:

1. **Three RMSNorm Variants (`AGENTS.md` §4):**
   - **Scaleless (`eps = 1e-5`):** `embed_norm` (`embed_gather_*` when `norm != 0`), `qk_norm` (unchanged in `glimmer_attn.cl`), `rmsnorm_scaleless`.
   - **Centered `(1 + w)`:**
     - `input_layernorm` & `pre_feedforward_layernorm`: **`eps = 1e-5f`** (pre-centered `1 + w` stored in `GlimmerWeights::layers[i].norm[0, 2]`).
     - `post_attention_layernorm` & `post_feedforward_layernorm`: **`eps = 1e-8f`** (pre-centered `1 + w` stored in `GlimmerWeights::layers[i].norm[1, 3]`, hardcoded `1.0e-8f` in `post_core()`).
   - **Standard uncentered `w` (`eps = 1e-5f`):** `model.language_model.norm` ONLY (`GlimmerWeights::final_norm`, loaded with `centered = false` in `glimmer_weights.cpp:74`, fed as `pre_w` into layer 51's second `post()` call with `1.0e-5f`).
2. **Exact BF16-Canonical Seam Contract & Unfused Bit-Identity:**
   - Residual is always rounded to BF16 (`round_bf`), written back to `res[i]`, and re-expanded via `bf(r)` before the pre-norm RMS reduction (preserving the exact BF16 residual stream read by DFlash-2, LiveTap, and the next layer).
   - **Critical:** Before QAT A8 quantization inside `rmsnorm_weighted_qat`, `post_norm_res_pre_norm_qat`, `attn_gate_qat_prequant`, and `swiglu_qat_prequant`, apply `bf(round_bf(v))` to each element (3 ALU ops, `0.000 ms` cost) and use the exact `qat_quant_g256` `(i * 16 + LANE) * 2` reduction order.
   - **Guarantees:**
     - Every fused QAT seam is **100% bit-for-bit identical** (`memcmp == 0` across `packed_a8`, `tok_scale`, `group_rowsum_bf16`) to running its unfused BF16 seam + `qat_quant_g256`.
     - `GlimmerReference` (`QatMode::A8Bf16`) and `test_runner_b70.cpp`'s `rel_l2 < 2.e-6` check pass without weakening tolerances.
     - `M = 1` decode (`head_rows == m`, fused layer 51 prequant) and `M = 2..32` prefill (`head_rows == 1 != m`, BF16 layer 51 + 1-row `qat_quant_g256`) produce **bit-identical FP32 logits**, preserving `decode parity` and `ce-verify --check-chunk-parity` (`chunk = N, 3, 1`).
     - `post_norm_res_pre_norm` and `post_norm_res_pre_norm_qat` share the exact same `post_core()` helper, guaranteeing bit-identical `res` (`!memcmp(r.p, rq.p, r.bytes)`).
3. **Exact `DFlash-2` Target Tap Capture Points:**
   - `glimmer_runner.cpp` copies `at<BF>(s.residual)` right after `layer(i, ...)` for `DFlash2Drafter::tap_layers = {1, 13, 25, 37, 49}`. Because `post_norm_res_pre_norm_qat` writes the exact BF16 updated residual to `s.residual`, DFlash-2 target feature taps are completely unchanged.
   - `GlimmerRunner::share_target()` still uses `QatLinearBackend::prepare_input` (`qat_quant_g256`) on drafter BF16 hidden states; `qat_quant_g256` remains intact in `qat_backend.cpp`.
4. **Zero-Cost `CE_ENABLE_TELEMETRY=0` Isolation & Verification/LiveTap Compatibility:**
   - No probe args, runtime telemetry branches, atomics, or timestamps in any `.cl` kernel or in `release` `glimmer_runner.cpp`.
   - `release` and `diagnostic` compile identical OpenCL sources → **21/21 identical embedded `.zebin` SHA-256 hashes**.
   - In `diagnostic` with `TelemetryPlan::Production`, the command list is identical to `release`.
   - In `diagnostic` with `TelemetryPlan::Verification`:
     - `Fault::PostEps` (`i == 0 && !ffn`): scales `x` by `sqrt(1e-3f)` before the seam call (works identically with `post_norm_res_pre_norm_qat`).
     - `TapPoint::PostAttnNorm` / `TapPoint::PostFfnNorm`: existing side-call with zeroed `tmp` residual via `post_norm_res_pre_norm` (unchanged).
     - `TapPoint::AttnPostGate`: if `i == 2 && fault == Fault::Gate`, runs the existing bypass into `gated` BF16 and passes `qat_prequantized = false` to `o_proj`; otherwise side-runs `attn_gate_apply` into `gated` solely for `tap(...)`, while the live forward path runs `attn_gate_qat_prequant` + `w.qat->gemm` (`qat_prequantized = true`) — guaranteeing **bit-identical logits between `Verification` and `Production`**!
     - `TapPoint::MlpResidual` and `LiveTap`: read `at<BF>(s.residual)` (unchanged).

---

## 3. Exact File-by-File Implementation Blueprint

**Files touched (5 files total; zero changes to `scratch.{hpp,cpp}`, `qat_gemv.cl`, `qat_backend.*`, `exl3_backend.*`, or `CMakeLists.txt`):**
1. `src/kernels/opencl/glimmer_seams.cl`
2. `src/model/glimmer_ops.hpp`
3. `src/model/glimmer_ops.cpp`
4. `src/model/glimmer_runner.cpp`
5. `tests/contract/test_seams_b70.cpp` *(plus conditional verification of `tests/contract/test_runner_b70.cpp` golden hash — see §3.5)*

### 3.1 `src/kernels/opencl/glimmer_seams.cl`

Keep `#pragma OPENCL EXTENSION cl_khr_fp16 : enable`, `#pragma OPENCL FP_CONTRACT OFF`, `GRF_MODE 128`, `-cl-fp32-correctly-rounded-divide-sqrt`, `0 B` spill.

#### New Shared Helpers

```c
#define WG_H 416       // 26 SIMD16 subgroups = H / 256
#define SG   get_sub_group_id()

inline float2 bf2(ushort2 x) { return as_float2(convert_uint2(x) << 16); }
inline ushort2 round_bf2(float2 x) {
    return (ushort2)(round_bf(x.s0), round_bf(x.s1));
}
inline float2 canon_bf2(float2 x) { return bf2(round_bf2(x)); }

// Exact 26-subgroup (WG=416) RMS reduction. Caller supplies 26-float slot in SLM.
inline float inv_rms_26(float squares, uint k, float eps, local float *tmp) {
    float s = sub_group_reduce_add(squares);
    if (!LANE) tmp[SG] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float pair = tmp[LANE] + (LANE < 10 ? tmp[LANE + 16] : 0.0f);
    s = sub_group_reduce_add(pair);
    return 1.0f / sqrt(s / (float)k + eps);
}

// Coalesced QAT g256 pack matching qat_gemv.cl's exact short8[tile_m][groups][8][16] layout.
// One subgroup owns one 256-group g; v[0..7] holds the 8 (i*16 + LANE) BF16-canonical pairs.
inline void qat_quant_pairs(const float2 v[8], global short *packed, global float *scales,
                            global ushort *rs, uint m, uint groups, uint row, uint g) {
    float peak = 0.0f, sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        peak = fmax(peak, fmax(fabs(v[i].s0), fabs(v[i].s1)));
        sum += v[i].s0 + v[i].s1;
    }
    peak = sub_group_reduce_max(peak);
    sum = sub_group_reduce_add(sum);
    if (!LANE) {
        uint idx = row * groups + g;
        scales[idx] = peak / 127.0f;
        rs[idx] = round_bf(sum);
    }
    float norm = as_float(clamp(254 - (int)(as_uint(peak) >> 23), 1, 254) << 23);
    float denom = peak * norm;
    bool valid = peak > 0.0f && isfinite(sum);
    uint base = (row / 8 * groups + g) * 128;
    uint r0 = row % 8;
    bool whole_tail_pad = (r0 == 0) && (row + 1 == m);
    bool partial_tail_pad = (r0 != 0) && (row + 1 == m);
    global short8 *packed8 = (global short8 *)packed;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        char2 q = valid ? convert_char2_sat_rte((v[i] * norm * 127.0f) / denom) : (char2)0;
        short s = as_short(q);
        uint slot = base + i * 16 + LANE;
        if (whole_tail_pad) {
            // Single coalesced 256 B UGM d32x4 store across the subgroup (M=1 hot path!).
            packed8[slot] = (short8)(s, 0, 0, 0, 0, 0, 0, 0);
        } else {
            packed[slot * 8 + r0] = s;
            if (partial_tail_pad) {
                for (uint r = r0 + 1; r < 8; ++r)
                    packed[slot * 8 + r] = 0;
            }
        }
    }
}
```

#### Kernel Specifications (All `SIMD16`, `GRF 128`, `0 B` spill)

| Kernel Name | Grid | WG | SLM (B) | Exact Behavior & Memory Pattern |
|---|---|---:|---:|---|
| `embed_gather_bf16` | `{M, 1, 1}` | `416` | `104` (`tmp[26]`) | Register-resident `float2 v[8]` via `vload2`/`vstore2`, `inv_rms_26(..., 1e-5f)` when `norm != 0`. Eliminates `26,624 B` SLM. |
| `embed_gather_qat_g256` | `{M, 1, 1}` | `416` | `104` (`tmp[26]`) | Subgroup `sg` loads `scale`/`offset` **once** (uniform across subgroup), reads 8 coalesced bytes (`1 byte = 2 nibbles = float2`), `inv_rms_26(..., 1e-5f)` when `norm != 0`, `vstore2`. Eliminates `26,624 B` SLM. |
| `rmsnorm_weighted` | `{M, 1, 1}` | `416` | `104` (`tmp[26]`) | Hoists `vload2` of `x` (`ushort2[8]`) and `w` (`float2[8]`) before barrier, runs `inv_rms_26(s, H, eps, tmp)`, writes `vstore2(round_bf2(v[i] * a * w[i]))`. |
| **`rmsnorm_weighted_qat`** *(new)* | `{M, 1, 1}` | `416` | `104` (`tmp[26]`) | Signature: `(const ushort *x, const float *w, short *packed, float *scales, ushort *rs, float eps, uint m)`. Same hoisted `vload2` + `inv_rms_26`, applies `v[i] = canon_bf2(v[i] * a * w[i])`, calls `qat_quant_pairs(v, ..., m, 26, ROW, SG)`. Zero extra barrier! |
| `post_norm_res_pre_norm` | `{M, 1, 1}` | `416` | `208` (`tmp[52]`) | Calls `post_core()` (hoists `x`, `res`, `post_w` before Barrier 1 [`eps=1e-8f`, `tmp[0..25]`]; updates `res` via `vstore2` & hoists `pre_w` before Barrier 2 [`eps=1e-5f`, `tmp[26..51]`]), writes `vstore2(round_bf2(v[i]))`. **Zero `v[H]` SLM!** |
| `post_norm_res_pre_norm_qat` | `{M, 1, 1}` | `416` | `208` (`tmp[52]`) | Calls the **exact same `post_core()`**, applies `v[i] = canon_bf2(v[i])`, calls `qat_quant_pairs(v, packed, scales, rs, m, 26, ROW, SG)`. **Zero barrier before QAT quant, zero `v[H]` SLM!** *(Codex A/B note: also benchmark hoisting `pre_w` before Barrier 1 on B70; keep it if `ocloc` spill stays `0 B` and seam ms improves.)* |
| `attn_gate_qat_prequant` | `{M * 16, 1, 1}` | `16` | `0` | **Add `uint pitch` parameter!** Signature: `(const float *x, const float *gate, const uint *signs, short *packed, float *scales, ushort *rs, uint m, uint pitch)`. `idx = get_group_id(0)`, `row = idx / 16`, `g = idx % 16`. Fast path (`!signs`, uniform): `vload2` × 8 on `x + row*4096` and `gate + row*pitch`, `v[i] = canon_bf2(xv * (1.0f / (1.0f + exp(-gv))))`, `qat_quant_pairs(v, ..., m, 16, row, g)`. Rotated path (`signs != nullptr`, contract tests): `had128` on `float8`, apply signs + sigmoid + `round_bf`, pack to exact same `short8` layout. |
| `swiglu_qat_prequant` | `{M * 39, 1, 1}` | `32` | `0` | **Add `uint pitch` parameter!** Signature: `(const float *gate, const float *up, short *packed, float *scales, ushort *rs, uint m, uint pitch)`. `idx = get_global_id(0) / 16`, `row = idx / 78`, `g = idx % 78`. `vload2` × 8 on `gate + row*pitch` and `up + row*pitch`, `sig = 1.0f / (1.0f + exp(-gv))`, `v[i] = canon_bf2((gv * sig) * uv)`, `qat_quant_pairs(v, ..., m, 78, row, g)`. |
| `norm_rot_in_a8` | `{M, 1, 1}` | `256` | `192` (`tmp[48]`) | Remove `local float v[H]`: 2-pass register-only (Pass 1 computes `rms_bf` + `had128` row `peak`, Pass 2 recomputes `had128` + quantizes + `sum`), matching `fwht128_in_suh_a8`. |
| `rot_out_swiglu_rot_in_a8` | `{M, 1, 1}` | `256` | `128` (`tmp[32]`) | Remove `local float v[FF]` (`79,872 B`!): 2-pass register-only (Pass 1 computes `had128` + SwiGLU + `had128` row `peak`, Pass 2 recomputes + quantizes + `sum`). |
| `rmsnorm_scaleless`, `add_residual_bf16`, `attn_gate_apply`, `swiglu_bf16` | unchanged | unchanged | `≤ 64` | Untouched (keeps `dflash2.cpp`'s `swiglu_bf16` call and EXL3/BF16 paths intact). |

**Module SLM Audit Result:** `xpu::glimmer_seams.slm_bytes` drops from **`80,000 B` → `208 B` (256 B HW-aligned)** — **`> 300×` reduction**, `< 0.25 KiB`.

#### Exact `post_core()` Reference Implementation

```c
__attribute__((always_inline))
inline void post_core(global const float *x, global ushort *res, global const float *post_w,
                      global const float *pre_w, local float *tmp, float2 out_v[8]) {
    const uint row_off = ROW * (H / 2) + SG * 128;
    const uint w_off = SG * 128;
    float2 xv[8], pw[8];
    ushort2 rv[8];
    float s1 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = row_off + i * 16 + LANE;
        uint wp = w_off + i * 16 + LANE;
        xv[i] = vload2(p, x);
        rv[i] = vload2(p, res);       // Hoisted before Barrier 1 (hides cold VRAM RTT)
        pw[i] = vload2(wp, post_w);   // Hoisted before Barrier 1 (hides cold VRAM RTT)
        s1 += xv[i].s0 * xv[i].s0 + xv[i].s1 * xv[i].s1;
    }
    const float a1 = inv_rms_26(s1, H, 1.0e-8f, tmp);      // Post-norm: ALWAYS eps = 1e-8!
    float2 prew[8];
    float s2 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = row_off + i * 16 + LANE;
        uint wp = w_off + i * 16 + LANE;
        prew[i] = vload2(wp, pre_w);  // Hoisted before Barrier 2 (hides cold VRAM RTT)
        ushort2 r = round_bf2(bf2(rv[i]) + xv[i] * a1 * pw[i]);
        vstore2(r, p, res);
        float2 rf = bf2(r);
        out_v[i] = rf;
        s2 += rf.s0 * rf.s0 + rf.s1 * rf.s1;
    }
    const float a2 = inv_rms_26(s2, H, 1.0e-5f, tmp + 26); // Pre-norm / final_norm: ALWAYS eps = 1e-5!
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        out_v[i] = out_v[i] * a2 * prew[i];
}
```

### 3.2 `src/model/glimmer_ops.hpp` & `src/model/glimmer_ops.cpp`

1. **Header (`glimmer_ops.hpp`) updates:**
   - Add `rmsnorm_weighted_qat`:
     ```cpp
     void rmsnorm_weighted_qat(List, const BF *x, const float *weight, const RotatedAct &out, NormSite);
     ```
   - Add defaulted `pitch` to QAT gate/SwiGLU methods (backward-compatible with existing call sites):
     ```cpp
     void attn_gate_qat_prequant(List, const float *attn, const float *gate, const uint32_t *mask,
                                 const RotatedAct &out, uint32_t gate_pitch = 4096);
     void swiglu_qat_prequant(List, const float *gate, const float *up, const RotatedAct &out,
                              uint32_t pitch = 19968);
     ```
2. **Implementation (`glimmer_ops.cpp`) updates:**
   - Update `Impl` kernel group sizes:
     - `embed{api, s, "embed_gather_bf16", 416}`
     - `embed_q{api, s, "embed_gather_qat_g256", 416}`
     - `weighted{api, s, "rmsnorm_weighted", 416}`
     - `weighted_q{api, s, "rmsnorm_weighted_qat", 416}` *(new)*
     - `post{api, s, "post_norm_res_pre_norm", 416}`
     - `post_q{api, s, "post_norm_res_pre_norm_qat", 416}`
     - `gate_q{api, s, "attn_gate_qat_prequant", 16}` (grid `a.M * (A / 256) = a.M * 16`)
     - `swiglu_q{api, s, "swiglu_qat_prequant", 32}` (grid `a.M * (F / 512) = a.M * 39`)
   - Validate `pitch >= A && a.M <= UINT32_MAX / pitch` (and `pitch % 2 == 0`) in `attn_gate_qat_prequant`, and `pitch >= F && a.M <= UINT32_MAX / pitch` (and `pitch % 2 == 0`) in `swiglu_qat_prequant`.
   - Implement `rmsnorm_weighted_qat`: check `activation(a, H, qat)`, `spec = cfg.norm_spec(site)`, `require(x && w && spec.has_weight)`, launch `impl->weighted_q(l, a.M, x, w, a.data, a.tok_scale, a.group_rowsum_bf16, float(spec.eps), a.M)`.

### 3.3 `src/model/glimmer_runner.cpp`

Exact dispatch changes for **all `M` (`M = 1..32` decode/verify AND `M > 32` prefill)**:

1. **Add `bool qat_prequantized = false` to `project(...)`:**
   ```cpp
   if (w.qat) {
       act = QatLinearBackend::bind_input(at<void>(a), a.bytes, rows, t.in_features);
       if (!qat_prequantized)
           w.qat->prepare_input(x, rows, t.rot, t.preferred_domain, act, queue);
       w.qat->gemm(act, t, y, queue);
       break;
   }
   ```
2. **Layer 0 entry in `forward<Spec>(...)`:**
   - If `w.qat`:
     ```cpp
     auto act = QatLinearBackend::bind_input(at<void>(s.hidden.activation), s.hidden.activation.bytes, m, H);
     ops.rmsnorm_weighted_qat(list(), at<BF>(s.residual), w.layers[0].norm[0], act, NormSite::InputLayernorm);
     ```
   - Else (EXL3 / BF16): existing `ops.rmsnorm_weighted(...)`.
3. **`post(unsigned i, unsigned m, bool ffn, bool prequant_qat)`:**
   - Keep existing `#if CE_ENABLE_TELEMETRY` verification block (`Fault::PostEps` scale + zero-residual `post_norm_res_pre_norm` side-call + `tap(...)`) completely intact!
   - Replace final production call:
     ```cpp
     if (prequant_qat) {
         auto act = QatLinearBackend::bind_input(at<void>(s.hidden.activation),
                                                 s.hidden.activation.bytes, m, H);
         ops.post_norm_res_pre_norm_qat(list(), x, at<BF>(s.residual), post_w, pre, act);
     } else {
         ops.post_norm_res_pre_norm(list(), m, x, at<BF>(s.residual), post_w, pre, hidden);
     }
     ```
4. **Inside `layer(unsigned i, unsigned m, const WideTreePlan *tree, bool prefill, bool prequant_final)`:**
   - **`qkvg`:** `project(i, 0, 4, s.hidden, m, {q, k, v, gate}, false, false, /*qat_prequantized=*/bool(w.qat));`
   - **Attention gate + `o_proj`:**
     - If `w.qat`:
       - Under `#if CE_ENABLE_TELEMETRY`: if `i == 2 && fault == Fault::Gate`, run existing bypass into `gated` and call `project(i, 4, 1, s.p2.gated, m, {prepared}, false, false, false)`. Else if `verification()`, side-run `ops.attn_gate_apply(l, m, attn, gate, nullptr, gated, pitch)` for `tap(i, TapPoint::AttnPostGate, gated, m * Q)`, then fall through to the production fused path!
       - Production fused path: bind `act = QatLinearBackend::bind_input(at<void>(s.p2.gated.activation), s.p2.gated.activation.bytes, m, Q)`, call `ops.attn_gate_qat_prequant(l, attn, gate, nullptr, act, pitch)`, then `project(i, 4, 1, s.p2.gated, m, {prepared}, false, false, /*qat_prequantized=*/true)`.
     - Else (EXL3 / BF16): existing `attn_gate_apply` + `project(...)`.
   - **Post-attn → pre-ffn seam:** `post(i, m, false, /*prequant_qat=*/bool(w.qat));`
   - **`mlp_gate_up`:** `project(i, 5, 2, s.hidden, m, {g, u}, false, false, /*qat_prequantized=*/bool(w.qat));`
   - **SwiGLU + `down_proj`:**
     - If `w.qat`: bind `act = QatLinearBackend::bind_input(at<void>(s.p4.swiglu.activation), s.p4.swiglu.activation.bytes, m, F)`, call `ops.swiglu_qat_prequant(l, g, g + F, act, 2 * F)`, then `project(i, 7, 1, s.p4.swiglu, m, {prepared}, false, false, /*qat_prequantized=*/true)`.
     - Else (EXL3 / BF16): existing `swiglu_bf16` + `project(...)`.
   - **Post-ffn → next input / final_norm seam:**
     - `const bool prequant_next = bool(w.qat) && (i + 1 < w.layers.size() || prequant_final);`
     - `post(i, m, true, prequant_next);`
5. **LM Head in `forward<Spec>(...)`:**
   - Pass `prequant_final = (head_rows == m)` to `layer(...)`.
   - Call `project(0, 0, 1, s.hidden, m, {raw}, /*head=*/true, /*all=*/head_rows > 1, /*qat_prequantized=*/bool(w.qat) && head_rows == m)`.
   - **Verify all `head_rows` cases:**
     - Decode (`m = 1, head_rows = 1`): `head_rows == m` is `true` → `0` `qat_quant_g256` launches!
     - Speculative / tree verify (`m = 16/24/32, head_rows = m`): `head_rows == m` is `true` → `0` `qat_quant_g256` launches!
     - Non-final prefill chunk (`m = 1024, head_rows = 0`): `head_rows == m` is `false` → layer 51 updates `residual` (and writes BF16), `lm_head` skipped; `208` `qat_quant_g256` launches eliminated!
     - Final prefill chunk (`m > 1, head_rows = 1`): `head_rows == m` is `false` → layer 51 writes BF16 `hidden`, `lm_head` runs 1 single-row `qat_quant_g256` on row `m - 1`; `208` `qat_quant_g256` launches eliminated and `M=1` vs `M=2..32` logits match bit-for-bit!

### 3.4 Scratch Buffer Impact (`src/core/scratch.{hpp,cpp}`)

**Zero changes.** `ScratchPlanner` already allocates `hidden.activation`, `p2.gated.activation`, and `p4.swiglu.activation` at 256-byte alignment with `std::max(qat, exl)` bytes.

### 3.5 Note on `tests/contract/test_runner_b70.cpp` Golden Hash

Changing `rmsnorm_weighted` and `post_norm_res_pre_norm` from `WG = 256` (16 subgroups × 26 elems) to `WG = 416` (26 subgroups × 16 elems) changes FP32 `sum(x^2)` summation associativity by `≤ 1–2` FP32 ULPs (`~1e-7`). Because outputs are BF16-rounded (7-bit mantissa), all values will almost certainly round identically and preserve both hardcoded `golden` hashes (`fed39526...` / `206b6869...`). If (and only if) a single synthetic element straddles a half-ULP BF16 boundary on B70:
- Verify `rel_l2 < 2.e-6` vs FP64 `GlimmerReference`, exact `winner` (`88` / `99`), bit-exact `decode parity`, bit-exact `diagnostic parity`, AND full 30B `token_sha256`/KL parity first;
- Update `glimmer_ref.cpp`'s `fp32` 26-subgroup reduction model (if `--abc` reports >1 element diff) and refresh the synthetic fixture `golden` hash in `test_runner_b70.cpp` with a comment recording the B70 receipt.

---

## 4. 5-Gate Kernel Contract & Planted Controls (`tests/contract/test_seams_b70.cpp`)

Update `tests/contract/test_seams_b70.cpp` to enforce all 5 Gates on every new and edited kernel:

1. **Gate 1 (Non-Finite Class Parity vs FP64):**
   - Extend `norms()` (`m == 10`, `classes = true`) to run `rmsnorm_weighted_qat` alongside `rmsnorm_weighted` for all 5 `NormSite`s and verify `NaN`, `+Inf`, `-Inf`, `-0.0`, denormals in `tok_scale`, `group_rowsum_bf16`, and `packed_a8`.
   - Retain existing `class` planted control (`check_bf(0, INFINITY)`).
2. **Gate 2 (5-Run Bit-Identical Repeatability & 256 B Guard Canaries):**
   - Run `repeat()` (5 passes, varied output fill `0x11 + pass`, `0xa5` 256 B guard bands) on `rmsnorm_weighted_qat`, `post_norm_res_pre_norm_qat`, and strided-`pitch` `attn_gate_qat_prequant` (`pitch = 8704`) / `swiglu_qat_prequant` (`pitch = 39936`).
   - Retain `canary` and `repeatability` planted controls.
3. **Gate 3 (Edge Shapes `M = {1, 7, 8, 9, 10, 16, 24, 32}` + Unfused-vs-Fused Bit-Identity + Planted Faults):**
   - Expand `m` sweep to `{1, 7, 8, 9, 16, 24, 32, 10}` (covers partial 8-row tiles, exact tiles, and W15/W23 verify widths).
   - **BF16-Canonical Oracle:** For QAT prequant seams, compute `ref_bf[i] = from_bf16(to_bf16(ref[i]))` and verify `quantized(a, ref_bf)` (`scale` within `1e-5`, `rs_bf16` within BF16 tolerance, `0` code delta, zero-padded rows `m .. ceil8(m)-1`).
   - **Unfused-vs-Fused Bit-Identity Check:** In `norms()`, `post()`, and `gates()` (including strided `pitch = 8704` for `attn_gate_qat_prequant` and `pitch = 39936` for `swiglu_qat_prequant`), run `QatLinearBackend::prepare_input` on the unfused BF16 output into a second `Guard` buffer and assert **`std::memcmp(fused_binding.ptr, unfused_binding.ptr, fused_binding.bytes) == 0`**!
   - **Planted Controls (must fail red):**
     - Retain `post epsilon` (`1e-5` vs `1e-8`) and `missing one` (`raw` vs `centered`) in `norms()`.
     - **Add explicit `post_eps = 1e-5` planted control inside `post()`** at `m == 1` against BOTH `r` (`post_norm_res_pre_norm`) and `rq` (`post_norm_res_pre_norm_qat`)!
     - **Add planted `wrong pitch` control inside `gates()`** verifying strided stacked buffers fail if `pitch = k` is passed for `m > 1`.
4. **Gate 4 (FP32 Accumulation Proof — `2^20` Cancellation Stress Test):**
   - Retain `cancellation(d)` on `attn_gate_qat_prequant` and **add `gate4_accumulation` checks on `swiglu_qat_prequant` and `post_norm_res_pre_norm_qat`** (note `{32768.0f, 1.0f, -32768.0f, 0.0f}` are exact in BF16, so `canon_bf2` preserves the exact `2^20` cancellation test!).
   - Retain `BF16 accumulator` planted control.
5. **Gate 5 (BMG-G31 Hardware Limits — `0 B` Spill, `128` GRF, Tight SLM Cap):**
   - In `audit(d)`, retain `gate5_hardware(bin)`, `bin.grf_mode == 128`, and all 3 planted controls (`spill`, `slm`, `grf`), AND **add explicit Opt-2 assertion**:
     ```cpp
     ensure(xpu::glimmer_seams.slm_bytes <= 1024, "Opt-2 SLM regression (> 1 KiB)");
     ```

---

## 5. Sequential B70 A/B Benchmark & Acceptance Gate

### 5.1 Pre-Flight Hygiene on `compute-b70` (`<user>@<b70-host>`)

Before any build/test/benchmark, verify the GPU is uncontended (never install packages or alter system services):

```bash
ss -tlnp | grep ':8000' || true
fuser -v /dev/dri/renderD* 2>&1 || true
./build/release/ce-inspect --device
```

### 5.2 Build, 19/19 CTests & `.zebin` Release/Diagnostic Parity

```bash
cmake --preset release && cmake --build --preset release
cmake --preset diagnostic && cmake --build --preset diagnostic
ctest --preset release --output-on-failure      # Must pass 19/19
ctest --preset diagnostic --output-on-failure   # Must pass 19/19

# Verify 0 B spill (except planted contract_spill), glimmer_seams SLM <= 1024 B,
# and 21/21 identical embedded .zebin SHA-256 hashes between release and diagnostic:
python3 - <<'PY'
import glob, os, re
def parse(root):
    out = {}
    for p in sorted(glob.glob(f"{root}/*.hpp")):
        t = open(p).read()
        m = re.search(r'sha256_hex\s*=\s*"([0-9a-f]+)"', t)
        if not m: continue
        spill = int(re.search(r'spill_bytes\s*=\s*(\d+)', t).group(1))
        slm   = int(re.search(r'slm_bytes\s*=\s*(\d+)', t).group(1))
        grf   = int(re.search(r'grf_mode\s*=\s*(\d+)', t).group(1))
        out[os.path.basename(p)] = (m.group(1), grf, spill, slm)
    return out
rel, diag = parse("build/release"), parse("build/diagnostic")
assert rel == diag and len(rel) == 21, f"mismatch or count={len(rel)}"
for k, (h, g, sp, slm) in rel.items():
    if "spill" not in k: assert sp == 0, f"{k} spilled {sp} B"
    print(f"{k:24s} GRF={g} spill={sp:4d} B SLM={slm:6d} B sha256={h[:16]}")
assert rel["glimmer_seams.hpp"][3] <= 1024, f"SLM regression: {rel['glimmer_seams.hpp'][3]}"
print("ALL 21 MODULES MATCH & PASS GATE 5")
PY
nm -C build/release/ce-verify build/release/ce-serve | grep -E 'TapRecorder|LiveTap|Autobrane' && exit 1 || echo "ZERO TELEMETRY SYMBOLS IN RELEASE"
```

### 5.3 Exactness & Quality Gates

```bash
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B
q=$m-INT4
v=build/release/ce-verify
d=build/diagnostic/ce-verify
p='Write a concise C++20 function to check if a number is prime.'

# 1. Chunk parity (widths N, 3, 1 bit-identical logits & SHA-256)
"$v" --check-chunk-parity "$q"

# 2. Speculative exactness (36/36 greedy + sampled vs serial)
"$v" --check-spec-parity "$q" --drafter "$r/DBlaze-P8" --max-tokens 64
"$v" --check-spec-parity "$m-exl3-5.0bpw" --drafter "$r/DBlaze-P8" --max-tokens 64

# 3. Graph vs non-graph decode exactness + 32-ID & 199-ID SHA-256
"$v" --generate "$q" --warmup --prompt "$p" --max-tokens 32
"$v" --generate "$q" --warmup --prompt "$p" --max-tokens 32 --no-graph
"$v" --generate "$q" --warmup --prompt "$p" --max-tokens 1024

# 4. KL shootout vs Phase 3.4 BF16 reference (set $gold to Phase 3.4 gold dir)
"$d" --shootout --qat "$q" --reference "$gold" --output opt2_qat
```

### 5.4 Sequential Performance Benchmarks (Record MHz, Power W, Temp °C, Pooled/Median tok/s, `token_sha256`)

1. **Per-Kernel Seam Stage Profile (reuse archived `speed.cpp` harness from `docs/benchmarks/p4-qat-vs-exl3-shootout.json`):**
   ```bash
   mkdir -p /tmp/opt2-prof && cd /tmp/opt2-prof
   python3 - "$b/docs/benchmarks/p4-qat-vs-exl3-shootout.json" <<'PY'
   import json, pathlib, sys
   files = json.load(open(sys.argv[1]))["provenance"]["external_harness"]
   for name in ("compile", "speed.cpp", "profile.hpp"):
       pathlib.Path(name).write_text("\n".join(files[name]) + "\n")
   PY
   printf 'b=%q\n' "$b" > env
   bash compile release speed
   ./speed "$q" 32768 profile
   ./speed "$m-exl3-4.0bpw" 32768 profile
   ```
2. **W23 DBlaze-P8 Speculative Suite (exact 4-prompt Phase 4 panel, greedy `T=0` & sampled `T=1`, copy off):**
   ```bash
   python3 - "$b/docs/benchmarks/p4-speculative.json" <<'PY' | \
       "$v" --bench-spec "$q" --drafter "$r/DBlaze-P8" --warmup --kv bf16 \
            --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95
   import json, sys
   prompts = json.load(open(sys.argv[1]))["prompts"]
   for w, t in [(0, 0), (23, 0), (0, 1), (23, 1)]:
       for dom in ("math", "coding", "edit", "prose"):
           print(f"{w} {t} 0 0 {prompts[dom]}")
   PY
   ```
   *(Verify the exact prompt schema key in `p4-speculative.json` before piping.)*

### 5.5 Hard Acceptance Criteria (Must Pass All Rows)

| Metric | Baseline (Phase 4) | Opt-2 Acceptance Gate | Projected |
|---|---:|---:|---:|
| `glimmer_seams` SLM / spill / GRF | `80,000 B` / `0 B` / `128` | **`≤ 1,024 B` / `0 B` / `128`** | `208 B` / `0 B` / `128` |
| QAT decode kernel launches / step | `786` (`209` `qat_quant_g256`) | **`577` (`0` `qat_quant_g256`)** | `577` |
| QAT 104× `post_norm` stage ms (profiled) | `2.541 ms` | **`< 0.80 ms`** | `0.42–0.62 ms` |
| QAT total seams + prequant ms (profiled) | `3.642 ms` (`2.813` + `0.830`) | **`< 1.00 ms`** | `0.71–0.92 ms` |
| Plain QAT `M=1` decode tok/s (graph) | `34.69 tok/s` | **`≥ 36.5 tok/s`** | `37.5–38.5 tok/s` |
| QAT W23 DBlaze-P8 greedy (`T=0`) tok/s | `144.29 tok/s` | **`≥ 152.0 tok/s`** | `152–156 tok/s` |
| QAT W23 DBlaze-P8 sampled (`T=1`) tok/s | `135.46 tok/s` | **`≥ 142.0 tok/s`** | `142–146 tok/s` |
| EXL3 4.0 104× `post_norm` ms (profiled) | `2.494 ms` | **`< 0.80 ms`** | `0.45–0.60 ms` |
| Exactness: chunk parity / spec parity / graph≡direct | Pass / 36/36 / Match | **Bit-identical `token_sha256` on all** | Exact match |
| QAT mean KL vs Phase 3.4 BF16 | `0.016319` | **`≤ 0.0165`** (zero regression) | `≈ 0.016319` |
| B70 CTests (`release` & `diagnostic`) | `19/19` & `19/19` | **`19/19` & `19/19`, 0 warnings** | `19/19` |
| Embedded `.zebin` SHA-256 (`release` ≡ `diagnostic`) | `21/21` | **`21/21` identical, 0 telemetry symbols in `release`** | `21/21` |
