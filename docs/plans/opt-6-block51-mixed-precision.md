# Opt-6 · Block-51 & `lm_head` Mixed-Precision Quality Recovery Blueprint

**Target Engine:** Arclight (`~/Projects/custom-engine`)  
**Target Hardware:** Intel Arc Pro B70 (`BMG-G31`, `deviceId = 0xe223`, measured memory roofline `540.9 GB/s`) on `compute-b70`  
**Target Model:** Meta Muse Glimmer 1.5 30B (`52` layers, `H = 6656`, `F = 19968`, `Q = 4096`, `KV = 256`, `V = 202048`)  
**Status:** Codex-Ready Architecture & Implementation Specification

---

## 1. Scientific Hypothesis & Exact Cost/Benefit Math

### 1.1 Empirical Problem Statement (Grounded in Phase 4 & Phase 6 Receipts)

From [`docs/benchmarks/p4-qat-vs-exl3-shootout.md`](../benchmarks/p4-qat-vs-exl3-shootout.md), [`docs/benchmarks/p4-speculative.md`](../benchmarks/p4-speculative.md), and [`docs/benchmarks/p6-final-serve.md`](../benchmarks/p6-final-serve.md):

| Checkpoint | Mean KL vs BF16 | Exact 32 IDs | Top-1 / Top-5 | Serial tok/s | W23 Greedy tok/s (`τ`) | W23 T=1 tok/s (`τ`) | Peak GiB (decode / +DBlaze) | Block-51 Autobrane `Δ` / `CKA` / `cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Meta INT4 QAT** (`4.125 bpw`) | `0.016319` | `2/4` (coding@16, prose@27) | `96.88%` / `82.81%` | `34.69` (`28.83 ms`) | `144.29` (`6.78`) | `135.46` (`6.39`) | `15.33` / `17.22` | `0.02412` / `0.99291` / `0.97185` |
| **EXL3 4.0 bpw** (`6-bit head`) | `0.005255` | `3/4` | `99.22%` / `89.84%` | `22.43` (`44.58 ms`) | — | — | `17.19` / — | — |
| **EXL3 5.0 bpw** (`6-bit head`) | `0.001535` | `4/4` | `100.00%` / `93.28%` | `22.39` (`44.66 ms`) | `108.98` (`7.24`) | `88.12` (`5.86`) | `20.19` / `21.84` | `0.00193` / `0.99983` / `0.99907` |
| **EXL3 6.0 bpw** (`6-bit head`) | `0.000528` | `4/4` | `100.00%` / `95.31%` | `16.71` (`59.84 ms`) | — | — | `23.19` / — | — |

The Frozen BF16 Autobrane residual geometry panel (`p6-final-serve.md`) reveals **where** INT4 QAT diverges from BF16:

| Block | Type | QAT Mean abs `Δ` | QAT CKA | QAT Mean `cos` | EXL3 5.0 `Δ` | EXL3 5.0 CKA | EXL3 5.0 `cos` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 14 | Local SWA | `0.00345` | `0.99967` | `0.99029` | `0.00110` | `0.99998` | `0.99932` |
| 15 | Global NoPE | `0.00435` | `0.99964` | `0.99066` | `0.00132` | `0.99998` | `0.99934` |
| 19 | Global NoPE | `0.01629` | `0.99920` | `0.98946` | `0.00183` | `0.99995` | `0.99931` |
| **51** | **Final Global NoPE** | **`0.02412`** | **`0.99291`** | **`0.97185`** | **`0.00193`** | **`0.99983`** | **`0.99907`** |

### 1.2 Why Block 51 and `lm_head` Are Uniquely High-Leverage

1. **Block 51 is the uncompensated terminal global layer (`51 % 4 == 3`, NoPE):**
   - Its `MlpResidual` is tapped *before* `lm_head`, proving the `CKA = 0.99291` / `cos = 0.97185` cliff is **strictly upstream of `lm_head`**.
   - Every post-norm in Glimmer uses centered `(1+w)` RMSNorm with `eps = 1e-8`, which amplifies late-layer outlier channels; unlike earlier blocks, Block 51 has zero downstream blocks to absorb its quantization error before `model.language_model.norm` (`StandardW`, `eps = 1e-5`) and softmax.
   - Because Autobrane measures cosine similarity *without* fitting any orthogonal rotation and QAT holds `cos = 0.9895–0.9907` through Block 19, QAT and BF16 share the **same coordinate basis** (no hidden-state permutation).
2. **`lm_head` is uniquely over-compressed in Meta INT4 QAT (`4.125 bpw` vs `6.0 bpw` in every EXL3 checkpoint):**
   - `lm_head` (`202,048 × 6,656 = 1.345B` params, `5.07%` of active linear params) maps directly to 202,048 logits. Softcapping (`20 * tanh(0.196116 * z / 20)`) is nearly linear near the argmax margin; `4.125 bpw` row noise flips near-tie rankings (`96.88%` top-1, `82.81%` top-5, coding diverging at token 16 and prose at token 27).
   - Even **EXL3 4.0 bpw** keeps `lm_head` at **6.0 bpw** and achieves `0.005255` KL (`3.11×` lower than QAT) and `3/4` exact greedy!
3. **Speculative acceptance bonus (`τ`) hypothesis:**
   - DBlaze-P8 was distilled against BF16 target logits. On the same 4-prompt W23 greedy benchmark (`p4-speculative.md`), EXL3 5.0 achieves `τ = 7.24` vs QAT's `τ = 6.78` (**`+6.8%` longer acceptance**).
   - Pulling QAT's output distribution closer to BF16 via a tiny Block-51 + `lm_head` overlay (and optionally Blocks `48–51`, which upgrades DFlash-2's final feature tap at Layer `49`) can partially or fully offset its `< 1 ms` weight-read overhead through higher `τ`.

### 1.3 Exact Parameter Census, Byte Deltas & Decode Latency Math

From `include/ce/model_config.hpp` (`MuseGlimmerConfig::glimmer_1_5_30b()`):

- **1 transformer block (`483,917,824` linear params):**
  - Attention (`q_proj 4096×6656`, `k_proj 256×6656`, `v_proj 256×6656`, `gate_proj 4096×6656`, `o_proj 6656×4096`): `85,196,800` params.
  - MLP (`gate_proj 19968×6656`, `up_proj 19968×6656`, `down_proj 6656×19968`): `398,721,024` params.
- **`lm_head`:**
  - Unpadded (`QAT`, `BF16`): `202,048 × 6,656 = 1,344,831,488` params.
  - EXL3 H128-padded (`N_pad = 202,112`): `202,112 × 6,656 = 1,345,257,472` params (`+0.032%`).
- **Base Pure Meta INT4 QAT (`FRAC_Q4_256`, `132 B / 256 params = 0.515625 B/param`):**
  - 1 block: `483,917,824 × 132 / 256 = 249,520,128 B` (`249.52 MB` / `237.96 MiB`).
  - 52 blocks: `12,975,046,656 B` (`12.975 GB` / `12.084 GiB`).
  - `lm_head`: `1,344,831,488 × 132 / 256 = 693,428,736 B` (`693.43 MB` / `661.31 MiB`).
  - **Total active linear traffic/token:** `13,668,475,392 B` (`13.668 GB` / `12.730 GiB`) → `25.270 ms` weight-read roofline at `540.9 GB/s` (measured serial decode: `28.83 ms` = `34.69 tok/s`, `87.6%` of weight-only roofline).

#### Exact Overlay Configurations (Base = `Muse-Glimmer-1.5-30B-INT4`)

| Config | Overlaid Tensors | Donor Format | Overlay Raw Bytes | `ΔBytes` vs QAT | `% Active Traffic` | `Δt_BW` (`540.9 GB/s`) | Est. Serial `Δt` / tok/s | Est. W23 Round `Δt` (`47.0 ms` base) | Net VRAM Delta (w/ tight slabs§) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base** | None (pure QAT) | `FRAC_Q4_256` | `0` | `0` | `0.00%` | `0.00 ms` | `28.83 ms` / `34.69` | `46.99 ms` / `144.3` | `+0.00 GiB` |
| **A1** | Block `51` | `EXL3 5.0`† | `302.65 MB` | `+53.13 MB` | `+0.39%` | `+0.098 ms` | `+0.30 ms` / `34.3` | `+0.40 ms` (`+0.85%`) | `+0.29 GiB` (QAT stays 13 slabs) |
| **A2** | Block `51` | `BF16`‡ | `967.84 MB` | `+718.32 MB` | `+5.26%` | `+1.328 ms` | Diagnostic‡ | Diagnostic‡ | `+0.90 GiB` |
| **B1** | `lm_head` | `EXL3 6.0`* | `1,009.36 MB` | `+315.93 MB` | `+2.31%` | `+0.584 ms` | `+1.16 ms` / `33.3` | `+1.6–2.0 ms` (`+3.4–4.3%`)** | `+0.94 GiB` (or `-0.06 GiB` if QAT drops 1 slab!) |
| **B2** | `lm_head` | `BF16`‡ | `2,689.66 MB` | `+1,996.23 MB` | `+14.60%` | `+3.691 ms` | Diagnostic‡ | Diagnostic‡ | `+2.50 GiB` |
| **C1** | Block `51` + `lm_head` | `EXL3 5.0` + `6.0`* | `1,312.01 MB` | **`+369.06 MB`** | **`+2.70%`** | **`+0.682 ms`** | `+1.46 ms` / `33.0` | `+2.0–2.4 ms` (`+4.3–5.1%` before `τ` gain) | **`+0.23 GiB`** (`+1.23` EXL3 `- 1.00` QAT slab!) |
| **C2** | Blocks `48–51` + `lm_head` | `EXL3 5.0` + `6.0`* | `2,219.96 MB` | `+528.45 MB` | `+3.87%` | `+0.977 ms` | `+2.36 ms` / `32.1` | `+3.2–3.8 ms` (`+6.8–8.1%` before `τ` gain) | `+0.07 GiB` (`+2.07` EXL3 `- 2.00` QAT slabs!) |
| **C3** | Block `51` + `lm_head` | `BF16`‡ | `3,657.50 MB` | `+2,714.55 MB` | `+19.86%` | `+5.019 ms` | Diagnostic‡ | Diagnostic‡ | `+2.41 GiB` (`+3.41` BF16 `- 1.00` QAT slab) |

*Notes:*
- `†` EXL3 uses per-tensor variable bit allocation; at nominal `5.0 bpw`, Block 51 trellis + `su`/`sv` is `302.65 MB` (`+53.13 MB`). If the `exl3-5.0bpw` checkpoint assigns `6.0 bpw` to Block 51 (common in EXL3 measurement schedules), Block 51 is `363.14 MB` (`+113.62 MB`, `+0.210 ms` BW). Both are dispatched transparently per tensor by `Exl3LinearBackend`.
- `*` `Muse-Glimmer-1.5-30B-exl3-5.0bpw` already stores `lm_head` at **6.0 bpw** (`1,008,943,104 B` trellis + `417,536 B` `su`/`sv` = `1,009.36 MB`), already on disk on `compute-b70`!
- `**` Empirical `p4-qat-vs-exl3-shootout.md` breakdown shows `EXL3 6.0` `lm_head` + ranking takes `2.397 ms` vs `QAT` `1.236 ms` (`+1.161 ms` at `M=1`). During W23 speculation, `DFlash2Drafter` calls `target.head` at `M=16`, which automatically engages `DFlash2Drafter`'s `Precision::S4` active projection mode (`dflash2.cpp:178`), keeping net draft overhead to only `+0.43 ms` (`7.99 ms → 8.42 ms` measured in `p4-speculative.md`), plus `~1.2–1.5 ms` on target verify `lm_head` (`M=24`).
- `§` **Critical `SlabAllocator` VRAM catch:** Current `SlabAllocator` (`src/xpu/ze_memory.cpp:54`) unconditionally allocates fixed `1 GiB` slabs, which would waste `~735 MiB` on a `289 MiB` Block-51 overlay and blow the `< +1 GiB` VRAM gate (`2.00 GiB` for Config C1 instead of `1.23 GiB`). Section 2.3 specifies a 5-line optional `chunk_bytes` parameter on `SlabAllocator` that reduces Config C1 net VRAM delta to **`+0.23 GiB`**!
- `‡` **Resident BF16 kernel caveat:** Arclight's existing `bf16_ref.cl` (`GlimmerOps::bf16_linear`) is a scalar 16-lane-per-output reference kernel with no multi-row weight reuse (`M=24` verify re-reads BF16 weights 24×). Resident BF16 overlay is therefore a **zero-new-kernel quality/KL/Autobrane upper-bound ablation**; production mixed-precision serving uses the already 5-Gate-verified **EXL3** overlay (`exl3_fixed` multi-row `T=1..4` + `int8_gemm` DPAS).

### 1.4 Recipe Caveat & Root-Cause Attribution Analysis (Weight Quant vs Activation Quant vs Cross-Checkpoint Drift)

From `docs/benchmarks/p4-qat-vs-exl3-shootout.md`:
> **Recipe caveat** — Meta specifies per-token FP16 activation scales and fractional Q4 group-32 global KV. This engine and its CPU reference use A8 per group of 256 with FP32 scales in the GPU kernel.

Before attributing all `0.016319` KL and Block-51 `CKA = 0.99291` drift to 4.125 bpw weight quantization, we must scientifically separate **four** candidate root causes:

1. **H1 — `lm_head` 4.125 bpw weight quantization:** Directly isolated by **Config B1** (`lm_head` EXL3 6.0) and **Config B2** (`lm_head` BF16). Cannot affect Block-51 Autobrane (tapped before `lm_head`), so B1/B2 cleanly separates logit-head error from residual-stream error.
2. **H2 — Late-block (Block 51 / Blocks 48–51) 4.125 bpw weight quantization:** Directly isolated by **Config A1** (Block 51 EXL3 5.0), **Config C1** (Block 51 + `lm_head`), and **Config C2** (`48–51` + `lm_head`), measured on both 4-domain KL and Block-51 Autobrane (`Δ`, `CKA`, `cos`).
3. **H3 — Activation quantization recipe (`per-group-256 FP32` vs Meta `per-token FP16` vs unquantized `BF16`):**
   - For PTQ, finer per-group-256 FP32 scales (`26` scales/row of `6656`, `78`/row of `19968`) have strictly higher SNR than coarser per-token FP16 scales (`1` scale/row).
   - However, because Meta INT4 is **QAT/QAD**, we must verify empirically whether per-group-256 helps (lower KL than per-token!) or introduces a QAT train/inference mismatch, AND how much KL remains even with **zero** activation quantization (`QatMode::Naive` = FP64 activations × exact dequantized QAT weights).
   - **Ablation mechanism (zero hot-path cost):** Add `QatMode::PerTokenA8Fp16` alongside existing `QatMode::A8Bf16` and `QatMode::Naive` in `src/quant/ref_cpu.{hpp,cpp}` and run a diagnostic comparison (`ce-verify --ablate-qat-act` or extending `--abc`) on fixed inputs / BOS+"Hello" + Block-51 fixed residual:
     - `KL(BF16 ‖ QAT_Naive)` = pure weight-quant + QAT-training drift.
     - `KL(BF16 ‖ QAT_A8_g256_fp32)` vs `KL(BF16 ‖ QAT_A8_per_token_fp16)` = exact sign and magnitude of the activation-scale recipe caveat!
4. **H4 — Cross-checkpoint QAT-vs-BF16 trajectory shift (CRITICAL RISK CHECK):**
   - `Muse-Glimmer-1.5-30B-INT4` underwent QAT/QAD training, whereas `exl3-5.0bpw` and `BF16` come from the pre-QAT BF16 checkpoint.
   - If QAT fine-tuning shifted the layer-50 residual manifold or norm scales relative to BF16, splicing a pre-QAT EXL3/BF16 Block 51 onto QAT Block 50's residual could yield diminishing returns or even *negative transfer* (higher KL than pure QAT).
   - **Pre-flight norm audit & norm-policy ablation:** Before running the shootout, measure `||norm_qat - norm_bf16||_2` on Block 51's 4 norms and `final_norm` (and check whether `--overlay-keep-base-norms` beats donor norms). See Section 5.4 for the exact decision tree if H4 triggers.

---

## 2. Clean Per-Layer / Per-Tensor Overlay Architecture

### 2.1 Design Principles (Zero Monolithic Hacks)

- **Dedicated module:** Put overlay specification, parsing, canonical serialization, and validation in `src/model/precision_overlay.{hpp,cpp}` (compiled into `ce_core` so host-only unit tests run without `ocloc`).
- **Load-time specialization, zero runtime overhead:** Every layer `i` and `lm_head` resolves its `CheckpointFormat` (`FRAC_Q4_256`, `EXL3`, or `BF16`) once in `GlimmerWeights`. `GlimmerRunner` dispatches per layer/head; Level Zero graph replay records the exact static kernel sequence with **zero runtime branch overhead**.
- **On-disk donor reuse:** Base checkpoint (`Muse-Glimmer-1.5-30B-INT4`) + donor checkpoint (`Muse-Glimmer-1.5-30B-exl3-5.0bpw`, `exl3-6.0bpw`, or `Muse-Glimmer-1.5-30B-BF16`) are both already resident on disk on `compute-b70`. No offline checkpoint repacking or merged safetensors files are required.
- **No `QuantFormat` enum pollution:** Keep `QuantFormat` (`FRAC_Q4_256`, `EXL3`, `FITQ_V1`, `FITQ_V2`) unchanged; represent per-layer, head, and embedding storage formats using `CheckpointFormat` (`FRAC_Q4_256`, `EXL3`, `BF16`).

### 2.2 Overlay Specification & Fail-Closed Grammar

```cpp
// src/model/precision_overlay.hpp
#pragma once
#include "ce/status.hpp"
#include <bitset>
#include <filesystem>
#include <string>
#include <string_view>

namespace ce {

struct PrecisionOverlaySpec {
    static constexpr uint32_t kMaxLayers = 52;

    std::filesystem::path donor_path;
    std::bitset<kMaxLayers> layers{};
    bool lm_head = false;
    bool keep_base_norms = false; // default false: load donor norms for overlaid blocks & final_norm for lm_head

    [[nodiscard]] bool empty() const noexcept { return layers.none() && !lm_head; }
    [[nodiscard]] bool has_layer(uint32_t i) const noexcept { return i < kMaxLayers && layers.test(i); }

    // Canonical sorted spec string, e.g. "48-51,lm_head" or "51,lm_head".
    [[nodiscard]] std::string canonical_spec() const;

    // Parse comma-separated items: "<idx>", "<lo>-<hi>", or "lm_head".
    // Fail-closed: rejects empty tokens, whitespace, duplicates, out-of-range
    // (>= layer_count), negative/non-numeric tokens, inverted ranges (hi < lo),
    // and unknown names (including "embed").
    [[nodiscard]] static Result<PrecisionOverlaySpec> parse(std::filesystem::path donor_dir,
                                                            std::string_view spec,
                                                            uint32_t layer_count = kMaxLayers,
                                                            bool keep_base_norms = false);
};

} // namespace ce
```

**Fail-Closed Validation Invariants (checked before any GPU memory allocation):**
1. CLI / API: `--precision-overlay` without `--overlay-layers` (or vice versa), or `--overlay-keep-base-norms` without an overlay → `ErrorCode::InvalidConfig`.
2. Empty spec, leading/trailing/consecutive commas (`"51,"`, `",51"`, `"51,,lm_head"`), duplicate layers (`"51,51"`, `"48-51,50"`), duplicate `"lm_head"`, inverted range (`"51-48"`), out-of-range (`"52"`, `"0-52"`), unknown token (`"embed"`, `"head"`, `"foo"`) → `ErrorCode::InvalidArgument`.
3. Base checkpoint format must be quantized (`FRAC_Q4_256` or `EXL3`).
4. Donor checkpoint format must be `FRAC_Q4_256`, `EXL3`, or `BF16` (reject `DFlash2` or unknown formats).
5. `Manifest::open(donor_path)` runs full Muse Glimmer geometry & inventory validation before a single GPU byte is allocated.

### 2.3 Tight Slab Sizing in `SlabAllocator` (Preventing 1 GiB Slab Waste)

Current `SlabAllocator` (`src/xpu/ze_memory.cpp:54`) allocates fixed `1 GiB` (`slab_bytes`) chunks. For an overlay `Exl3LinearBackend` holding Block 51 (`288.6 MiB`) + `lm_head` (`962.6 MiB`), fixed 1 GiB slabs allocate `2.00 GiB` instead of `1.23 GiB`!

**Exact fix (`src/xpu/ze_memory.{hpp,cpp}`):**
- Add an optional `uint64_t min_slab_bytes = slab_bytes` parameter to `SlabAllocator`'s constructor (defaulting to `slab_bytes = 1ULL << 30`, preserving 100% existing behavior for full-model backends):
  ```cpp
  explicit SlabAllocator(std::shared_ptr<ZeContext> context, bool uncompressed = false,
                         uint64_t min_slab_bytes = slab_bytes)
      : context_(std::move(context)), uncompressed_(uncompressed),
        min_slab_bytes_(min_slab_bytes) {}
  ```
- Track `current_slab_bytes_` alongside `used_` in `SlabAllocator`.
- In `allocate(bytes, alignment)`:
  - Check `offset <= current_slab_bytes_ - bytes` against the active slab.
  - When allocating a new slab:
    ```cpp
    constexpr uint64_t kAlign = 4ULL << 20; // 4 MiB granularity
    uint64_t rounded = (bytes + kAlign - 1) & ~(kAlign - 1);
    uint64_t alloc_size = std::min(slab_bytes, std::max(min_slab_bytes_, rounded));
    ```
- Pass `uint64_t slab_hint = ze::SlabAllocator::slab_bytes` to `Exl3LinearBackend(ctx, slab_hint)` and `QatLinearBackend(ctx, slab_hint)`.
- In `GlimmerWeights`: when a backend is instantiated *only* for overlaid tensors (`!base_uses_backend`), pass `slab_hint = 64ULL << 20` (64 MiB minimum slab). Result:
  - Block 51 EXL3 (`288.6 MiB` across 8 tensors) → `~320 MiB` allocated (not `1.00 GiB`).
  - `lm_head` EXL3 6.0 (`962.2 MiB`) → `964 MiB` slab (fits in 1 slab `<= 1 GiB`).
  - Block 51 + `lm_head` (`1,251 MiB`) → `1.25 GiB` EXL3 minus `1.00 GiB` freed QAT slab = **`+0.25 GiB` net VRAM**!

### 2.4 Per-Layer & Per-Head Dispatch & Boundary Seam Compatibility

#### Layer Boundary Proof (Zero Extra Seam Kernels, Zero `ScratchPlanner` Changes)

Trace every data boundary in `src/model/glimmer_runner.cpp`:
1. **Input to layer `i`:** `s.hidden.bf16` (`BF16 [m, 6656]`), produced by `rmsnorm_weighted` (before layer 0) or `post_norm_res_pre_norm` (at the end of layer `i-1`). **Identical for QAT, EXL3, and BF16.**
2. **Q/K/V/Gate projection & Attention:**
   - QAT layer (`layers[i].format == FRAC_Q4_256`): 1 stacked `qkvg` GEMM writes `[m, Q+K+K+Q]` at `s.p1.q` (`pitch = 8704`); `kv->prepare_qk_and_store` / `kv->record_step` and `ops.attn_gate_apply` take `pitch = 8704`.
   - EXL3 / BF16 layer: 4 separate dense projections write `{s.p1.q, s.p1.k, s.p1.v, s.p1.gate}`; `kv->prepare_qk_and_store` / `kv->record_step` take `stride = 0`, and `ops.attn_gate_apply` takes `gate_pitch = 4096`.
   - `s.p2.gated.bf16` (`BF16 [m, 4096]`) is always dense BF16 regardless of layer format!
3. **`o_proj` & Post-Attention Seam:**
   - Outputs dense FP32 `[m, 6656]` into `s.projection`.
   - `post_norm_res_pre_norm` consumes FP32 `s.projection`, updates BF16 `s.residual`, and outputs BF16 `[m, 6656]` into `s.hidden.bf16`. **Format-agnostic.**
4. **MLP `gate`/`up` & SwiGLU:**
   - QAT layer: 1 stacked `gate_up` GEMM writes `[m, 2*F]` at `s.p3.gate`; `ops.swiglu_bf16` takes `up = g + F`, `pitch = 2 * F`.
   - EXL3 / BF16 layer: 2 separate dense projections write `{s.p3.gate, s.p3.up}`; `ops.swiglu_bf16` takes `up = u`, `pitch = F`.
   - `s.p4.swiglu.bf16` (`BF16 [m, 19968]`) is always dense BF16!
5. **`down_proj` & Post-FFN Seam → Next Layer or `lm_head`:**
   - Outputs dense FP32 `[m, 6656]` into `s.projection`.
   - `post_norm_res_pre_norm` updates `s.residual` and outputs BF16 `[m, 6656]` into `s.hidden.bf16` using `layers[i+1].norm[0]` (or `final_norm` at `i == count - 1`). **Format-agnostic.**
6. **`ScratchPlanner` (`src/core/scratch.cpp`):**
   - Already reserves `std::max(qat_scratch, exl_scratch)` for `hidden.activation`, `p2.gated.activation`, `p4.swiglu.activation`.
   - Already reserves H128-padded `((vocab_size + 127) & ~127) = 202,112` floats per row in `head.logits`.
   - **Zero changes needed in `ScratchPlanner`.**

#### Complete Audit of Every Global `w.qat` Assumption to Replace

Every single place in the codebase that currently branches on `if (w.qat)` assuming a uniform checkpoint **must** be updated to per-site format checks:

| File & Location | Current Code | Required Mixed-Precision Dispatch |
|---|---|---|
| `src/model/glimmer_runner.cpp:176` (`project`) | `if (w.qat) { ... break; }` | `const auto fmt = head ? w.head_format : w.layers[layer].format;` dispatch `FRAC_Q4_256` / `EXL3` / `BF16` |
| `src/model/glimmer_runner.cpp:207` (`gather`) | `if (w.qat) embed_gather_qat_g256(w.storage[0..2])` | `if (w.embed_format == CheckpointFormat::FRAC_Q4_256)` using explicit typed pointers `w.embed_codes/scale/offset` vs `w.embed_bf16` |
| `src/model/glimmer_runner.cpp:240-274` (`layer`) | `if (w.qat)` for `k/v/gate`, `record_step`, `prepare_qk_and_store`, `attn_gate_apply`, `swiglu_bf16` | `const bool stacked = w.layers[i].format == CheckpointFormat::FRAC_Q4_256;` |
| `src/model/glimmer_runner.cpp:369` (`wide_prefill`) | `if (w.qat) return true;` | Loop over every `l` in `w.layers`: `FRAC_Q4_256` ok; `EXL3` requires all 8 `l.linear[j].preferred_domain == A8_W8_XMX`; `BF16` returns `false` |
| `src/model/glimmer_runner.cpp:479-488` (`share_target`) | `p.w.qat ? QatLinearBackend : Exl3LinearBackend` | Dispatch on `p.w.head_format` (`FRAC_Q4_256` / `EXL3` / `BF16`) |
| `src/model/glimmer_runner.cpp:504` (`cached_prefill`) | `PrefixFingerprint{p.w.checkpoint_id + ..., p.w.head.format, ...}` | Populate `fp.overlay_id = p.w.overlay_id`, safe `fp.quant_format = p.w.head_quant_format()` |
| `src/model/spec_runner.cpp:15` (`SpecRunner`) | `drafter(..., weights.head.format)` | `drafter(..., weights.head_quant_format())` |
| `src/serve/engine_adapter.cpp:122` (`ServeEngine::load`) | `stats.quant_format = loaded->weights.qat ? "FRAC_Q4_256" : "EXL3";` | `stats.quant_format = loaded->weights.format_summary();` |
| `apps/verify/phase5.cpp:385` (`phase5`) | `check(bool(w.qat), "expected Meta INT4 QAT");` | `check(w.base_format == CheckpointFormat::FRAC_Q4_256, ...)` |

### 2.5 DFlash-2 / `DBlaze-P8` Interaction

1. **Shared `lm_head` callback (`GlimmerRunner::share_target()`):**
   - `DFlash2Drafter::propose()` invokes `target.head(cmd.get(), p.normalized, p.logits)` with `rows = 16`, expecting FP32 `[16, target.pitch]` raw logits (`p.logits` is already allocated for `16 × 202,112` floats at `dflash2.cpp:102`).
   - `GlimmerRunner::share_target()` returns `p.pitch()` (`202,112` when `head_format == EXL3`, `202,048` when `head_format == FRAC_Q4_256` or `BF16`), which already passes `DFlash2Drafter::propose`'s `require(target.pitch >= V && target.pitch <= 202112)`.
   - Inside the head lambda, dispatching on `p.w.head_format` transparently uses:
     - `QatLinearBackend` when `head_format == FRAC_Q4_256`,
     - `Exl3LinearBackend` when `head_format == EXL3` (calling `bind_input(..., t.preferred_domain)` + `prepare_input` + `gemm`),
     - `p.ops.bf16_linear(list, rows, x, p.w.head_bf16, out, H, p.w.vocab, p.w.vocab)` when `head_format == BF16`.
2. **Drafter precision adaptation & identity (`src/model/dflash2.cpp`):**
   - `DFlash2Drafter` already adapts its active attention/conv projections based on `target_head` (`dflash2.cpp:178`):
     `const auto active = target_head == QuantFormat::EXL3 ? Precision::S4 : Precision::S8;`
   - When `lm_head` is overlaid with EXL3 6.0, `weights.head_quant_format()` returns `QuantFormat::EXL3`, automatically engaging the faster `S4`-active drafter profile (`~8.42 ms` vs `7.99 ms`, `+0.43 ms` net!).
   - **Bugfix in `dflash2.cpp:250`:** Currently `checkpoint_id` appends `"mixed-s4-s8"` regardless of `active`. Change to:
     ```cpp
     const char *tag = dense ? "bf16"
                     : !m.exl3.empty() ? "exl3"
                     : (target_head == QuantFormat::EXL3 ? "mixed-s4-fc8" : "mixed-s4-s8");
     checkpoint_id = m.identity() + tag;
     ```
     This guarantees draft KV rings produced by `Precision::S4` `l.k`/`l.v` never alias with `Precision::S8` `l.k`/`l.v`.
3. **Tap layers (`{1, 13, 25, 37, 49}`):**
   - Config A1/C1 overlays Block 51 (after tap 49), so draft context features are bit-identical to pure QAT; only target acceptance changes.
   - Config C2 overlays Blocks `48–51`, upgrading tap 49's residual directly.

### 2.6 `PrefixFingerprint` Isolation & CEPC v1 Backward Compatibility

In `src/model/prefix_cache.hpp`:
```cpp
struct PrefixFingerprint {
    std::string checkpoint_id;
    QuantFormat quant_format = QuantFormat::FRAC_Q4_256;
    KvFormat kv_format = KvFormat::BF16; // Global layers. Local rings are BF16.
    bool has_drafter = false;
    std::string drafter_id; // Include both checkpoint identity and precision.
    uint32_t block_tokens = 256;
    std::string overlay_id; // Empty when no precision overlay is active.
    bool operator==(const PrefixFingerprint &) const = default;
};
```

In `src/model/prefix_cache.cpp` (`keys()`):
```cpp
    add_string("ce.prefix.v1");
    add_string(fp.checkpoint_id);
    h.update_u32(static_cast<uint32_t>(fp.quant_format));
    h.update_u32(static_cast<uint32_t>(fp.kv_format));
    h.update_u32(fp.has_drafter);
    add_string(fp.drafter_id);
    h.update_u32(fp.block_tokens);
    if (!fp.overlay_id.empty()) {
        add_string("ce.overlay.v1");
        add_string(fp.overlay_id);
    }
```

- **Zero regression on existing `.cepc` caches:** When `overlay_id.empty()`, the hashed byte stream is bit-identical to Phase 5/6.
- **Zero collision under any overlay:** `GlimmerWeights::overlay_id` is constructed deterministically as:
  `donor.identity() + ":" + std::string(donor.format_name()) + ":" + spec.canonical_spec() + (spec.keep_base_norms ? ":base_norms" : ":donor_norms")`
  Thus:
  - Pure QAT vs QAT + Block 51 EXL3 (`overlay_id` non-empty) → **miss**.
  - QAT + Block 51 EXL3-5.0 vs QAT + Block 51 EXL3-6.0 (different `donor.identity()`) → **miss**.
  - QAT + Block 51 EXL3 vs QAT + Block 51 BF16 (different `donor.identity()` & format) → **miss**.
  - QAT + Block 51 vs QAT + Block 51 + `lm_head` (different `canonical_spec()`) → **miss**.
  - Donor norms vs `--overlay-keep-base-norms` → **miss**.

### 2.7 Level Zero Graph Replay Compatibility

- `w.layers[i].format` and `w.head_format` are immutable after `GlimmerWeights` construction.
- Inside `GlimmerRunner::Impl::replay()`, `forward<Spec>(tokens, m, nullptr)` records the static per-layer kernel sequence onto `ZeRecordedGraph`:
  - Layers `0..50` append `qat_quant_g256` + `qat_linear_s8s4_*` + stacked `kv->record_step` + `attn_gate_apply` + `swiglu_bf16`.
  - Layer `51` appends `fwht128_in_suh_a8` + `pack_a8` + `exl3_b{5,6}_{1..4}` + `fwht128_out_svh` + unstacked `kv->record_step` + `attn_gate_apply` + `swiglu_bf16`.
  - `lm_head` appends `fwht128_in_suh_a8` + `pack_a8` + `exl3_b6_{1..4}` + `fwht128_out_svh` + `logit_softcap_topk64`.
- **Zero runtime branches** execute during graph replay!
- **Resident BF16 graph safety:** Add `void GlimmerOps::prepare_bf16_linear();` (or load `xpu::bf16_ref` eagerly in `GlimmerRunner::Impl` constructor whenever `w.has_bf16_overlay()`) so `zeModuleCreate` never runs lazily during graph recording.

---

## 3. Exact File-by-File Implementation Specification

### 3.1 `src/model/precision_overlay.hpp` & `src/model/precision_overlay.cpp` (NEW)
- Implement `PrecisionOverlaySpec` as defined in Section 2.2.
- `parse(donor_dir, spec, layer_count, keep_base_norms)`:
  - Reject empty `donor_dir` or empty `spec`.
  - Split `spec` strictly on `','`; reject any empty part or whitespace.
  - If part == `"lm_head"`: reject if `out.lm_head` already true, else set `out.lm_head = true`.
  - Else if part contains `'-'`: split into `lo_str` and `hi_str` (reject multiple `'-'`); parse unsigned `uint32_t` via `std::from_chars` (reject signs, hex, leading/trailing garbage); require `lo <= hi && hi < layer_count`; for each `i` in `[lo, hi]`, reject if `out.layers.test(i)` already set, else `out.layers.set(i)`.
  - Else: parse unsigned `uint32_t idx`; require `idx < layer_count` and `!out.layers.test(idx)`; set `out.layers.set(idx)`.
  - Return error if `out.empty()`.
- `canonical_spec()`: emit coalesced ascending runs (`48-51` for contiguous `>= 2` or single `51`), followed by `,lm_head` if `lm_head` is set (or `"lm_head"` if no layers).
- Add `src/model/precision_overlay.cpp` to `ce_core` in `CMakeLists.txt`.

### 3.2 `src/xpu/ze_memory.{hpp,cpp}`, `src/quant/exl3_backend.{hpp,cpp}`, `src/quant/qat_backend.{hpp,cpp}`
- `SlabAllocator`: add `uint64_t min_slab_bytes = slab_bytes` parameter (default `1 GiB`) and `uint64_t current_slab_bytes_ = 0;` member; validate `min_slab_bytes <= slab_bytes`. When allocating a fresh slab, size it to `std::min(slab_bytes, std::max(min_slab_bytes_, align_up(bytes, 4 MiB)))`.
- `Exl3LinearBackend(std::shared_ptr<ze::ZeContext>, uint64_t min_slab_bytes = ze::SlabAllocator::slab_bytes)` → forwards `min_slab_bytes` to `Impl::slabs`.
- `QatLinearBackend(std::shared_ptr<ze::ZeContext>, uint64_t min_slab_bytes = ze::SlabAllocator::slab_bytes)` → forwards `min_slab_bytes` to `Impl::slabs`.

### 3.3 `src/model/glimmer_weights.{hpp,cpp}`
Update `GlimmerWeights`:
```cpp
struct PrecisionOverlay {
    const Manifest *donor = nullptr;
    PrecisionOverlaySpec spec{};
};

struct GlimmerWeights {
    struct Layer {
        CheckpointFormat format = CheckpointFormat::FRAC_Q4_256;
        std::array<float *, 4> norm{};
        // QAT stacks Q,K,V,gate at 0 and gate,up at 5.
        std::array<QuantTensor, 8> linear{};
        // Non-null only when format == CheckpointFormat::BF16 (resident overlay).
        std::array<const uint16_t *, 8> bf16{};
    };
    GlimmerWeights(std::shared_ptr<ze::ZeContext>, const Manifest &, uint32_t count = 52,
                   uint32_t vocab = 202048, std::optional<PrecisionOverlay> overlay = std::nullopt);

    std::shared_ptr<ze::ZeContext> ctx;
    CheckpointFormat base_format = CheckpointFormat::FRAC_Q4_256;
    CheckpointFormat embed_format = CheckpointFormat::FRAC_Q4_256;
    CheckpointFormat head_format = CheckpointFormat::FRAC_Q4_256;
    std::unique_ptr<QatLinearBackend> qat;
    std::unique_ptr<Exl3LinearBackend> exl;
    std::vector<Layer> layers;
    const uint8_t *embed_codes{};
    const uint16_t *embed_scale{};
    const uint16_t *embed_offset{};
    const uint16_t *embed_bf16{};
    float *final_norm{};
    QuantTensor head{};
    const uint16_t *head_bf16{};
    uint32_t vocab;
    std::string checkpoint_id;
    std::string overlay_id;      // Empty if no overlay; hashed into PrefixFingerprint
    std::string overlay_summary; // Human-readable, e.g. "EXL3(51,lm_head)"
    std::vector<ze::ZeBuffer> storage;

    [[nodiscard]] bool has_bf16_overlay() const noexcept;
    [[nodiscard]] QuantFormat head_quant_format() const noexcept;
    [[nodiscard]] std::string format_summary() const;
#if CE_ENABLE_TELEMETRY
    const Manifest *streamed{};
#endif
};
```
Implementation details in `glimmer_weights.cpp`:
1. Validate overlay before any GPU allocation:
   - If `overlay` is present and `!overlay->spec.empty()`:
     - Require `overlay->donor != nullptr`, base is `FRAC_Q4_256` or `EXL3` (never streamed `BF16` or `DFlash2`), donor is `FRAC_Q4_256`, `EXL3`, or `BF16`.
     - Require every set bit in `overlay->spec.layers` is `< count`.
     - Call `overlay->donor->sequential_reads()`.
2. Upload embeddings from base manifest using explicit typed pointers (`embed_codes/scale/offset` for QAT, `embed_bf16` for EXL3).
3. Upload norms:
   - `final_norm`: read from donor if `overlay && overlay->spec.lm_head && !overlay->spec.keep_base_norms`, else from base.
   - Layer `i` norms: read from donor if `overlay && overlay->spec.has_layer(i) && !overlay->spec.keep_base_norms`, else from base.
4. Instantiate backends lazily only if needed by at least one layer or `lm_head`:
   - `need_qat`, `need_exl`: instantiate with `SlabAllocator::slab_bytes` (`1 GiB`) if used by base, else `64 MiB` (`64ULL << 20`) if overlay-only!
5. Load each layer `i` from `(is_overlaid ? *overlay->donor : m)`:
   - Set `l.format = src.format`.
   - If `FRAC_Q4_256`: stack `qkvg` (4) at `0`, `o_proj` (1) at `4`, `mlp_gu` (2) at `5`, `down_proj` (1) at `7` via `qat->load(src, names)`.
   - If `EXL3`: load all 8 matrices via `exl->load(src, name)`.
   - If `BF16`: validate each `src.text.at(name + ".weight").require(name, "BF16", {widths[j], k})` and upload directly into `storage` (`upload(t.bytes)`), storing pointer in `l.bf16[j]` and setting `l.linear[j].in_features = k`, `l.linear[j].out_features = widths[j]`.
6. Load `lm_head` from `(head_overlaid ? *overlay->donor : m)`:
   - Set `head_format = src.format`.
   - If `FRAC_Q4_256`: `head = qat->load(src, {"lm_head"})`.
   - If `EXL3`: `head = exl->load(src, "lm_head")`.
   - If `BF16`: validate `src.text.at("lm_head.weight").require("lm_head", "BF16", {v, 6656})`, upload to `storage` (`head_bf16`), set `head.in_features = 6656`, `head.out_features = v`.
   - Validate `head.in_features == 6656` and `head.out_features == (head_format == EXL3 ? (v + 127) / 128 * 128 : v)`.
7. Evict mmap on both `m` and `overlay->donor`.
8. Populate `overlay_id` and `overlay_summary`:
   - `overlay_id = donor.identity() + ":" + std::string(donor.format_name()) + ":" + spec.canonical_spec() + (spec.keep_base_norms ? ":base_norms" : ":donor_norms");`
   - `overlay_summary = std::string(donor.format_name()) + "(" + spec.canonical_spec() + ")";`
   - `format_summary()` returns `std::string(base_name) + (overlay_summary.empty() ? "" : "+" + overlay_summary)`.
   - `head_quant_format()` returns `head_format == CheckpointFormat::EXL3 ? QuantFormat::EXL3 : QuantFormat::FRAC_Q4_256` (safe for `DFlash2Drafter` & `PrefixFingerprint` validation; `BF16` head is further disambiguated by `overlay_id`).

### 3.4 `src/model/glimmer_ops.{hpp,cpp}` & `src/model/glimmer_runner.{hpp,cpp}`
- `GlimmerOps`: add `void prepare_bf16_linear();` (idempotently loads `xpu::bf16_ref` & creates `impl->bf16` kernel). Call it in `GlimmerRunner::Impl` constructor when `w.has_bf16_overlay()`.
- `GlimmerRunner::Impl`:
  - Apply every site change from the table in Section 2.4 (`project`, `gather`, `layer`, `wide_prefill`, `share_target`, `cached_prefill`).
  - In `project(...)`:
    ```cpp
    const CheckpointFormat fmt = head ? w.head_format : w.layers[layer].format;
    for (unsigned j = first; j < first + count; ++j) {
        auto y = outputs.begin()[j - first];
    #if CE_ENABLE_TELEMETRY
        if (w.streamed) {
            stream(head ? "lm_head" : layer_root(layer) + linear_names[j], x, y, rows);
            continue;
        }
    #endif
        const auto &t = head ? w.head : w.layers[layer].linear[j];
        if (fmt == CheckpointFormat::FRAC_Q4_256) {
            act = QatLinearBackend::bind_input(at<void>(a), a.bytes, rows, t.in_features);
            w.qat->prepare_input(x, rows, t.rot, t.preferred_domain, act, queue);
            w.qat->gemm(act, t, y, queue);
            break;
        }
        if (fmt == CheckpointFormat::BF16) {
            const uint16_t *bf = head ? w.head_bf16 : w.layers[layer].bf16[j];
            ops.bf16_linear(list(), rows, x, bf, y, t.in_features, t.out_features, t.out_features);
            continue;
        }
        if (!act.data || act.domain != t.preferred_domain)
            act = Exl3LinearBackend::bind_input(at<void>(a), a.bytes, rows, t.in_features,
                                                t.preferred_domain);
        w.exl->prepare_shared(x, t, act, queue);
        w.exl->gemm(act, t, y, queue);
    }
    ```
  - In `cached_prefill(...)`:
    ```cpp
    PrefixFingerprint fp{p.w.checkpoint_id + (wide ? "/dpas" : "/serial"),
                         p.w.head_quant_format(), p.format, bool(d),
                         d ? d->identity() : "", p.block_tokens, p.w.overlay_id};
    ```

### 3.5 `src/model/dflash2.cpp`, `src/model/spec_runner.cpp`, `src/model/prefix_cache.{hpp,cpp}`
- `dflash2.cpp:250`: include `"mixed-s4-fc8"` vs `"mixed-s4-s8"` in `DFlash2Drafter::checkpoint_id`.
- `spec_runner.cpp:15`: pass `weights.head_quant_format()` to `DFlash2Drafter`.
- `prefix_cache.{hpp,cpp}`: add `std::string overlay_id;` to `PrefixFingerprint` and domain-separated hash in `keys()`.

### 3.6 CLI & Serving Surface (`apps/verify/`, `apps/serve/`, `src/serve/`)
1. **Shared CLI flags in both `ce-verify` (`apps/verify/main.cpp`) and `ce-serve` (`apps/serve/main.cpp`):**
   - `--precision-overlay <donor_checkpoint_dir>`
   - `--overlay-layers <spec>` (e.g., `51`, `lm_head`, `51,lm_head`, `48-51,lm_head`)
   - `--overlay-keep-base-norms` (boolean flag, default off)
2. **`ce-verify` integration:**
   - Wire optional `PrecisionOverlaySpec` into `--generate`, `--check-chunk-parity`, `--check-spec-parity`, `--bench-spec`, `--check-prefix-parity`, `--shootout` (`apps/verify/shootout.{hpp,cpp}`), and `--autobrane` (`apps/verify/phase6.{hpp,cpp}`).
   - In `shootout.cpp`: record `"precision_overlay"` and `"overlay_layers"` in `run.json` when active.
   - In `phase6.cpp`: allow `--autobrane --bf16 <bf16> --qat <qat> --quant <exl3> [--precision-overlay <donor> --overlay-layers <spec>]` so the QAT candidate in Autobrane runs *with* the overlay against the exact same frozen BF16 CEAB bank, and print `"overlay": "<summary>"` in the JSON output!
3. **`ce-serve` & HTTP API (`src/serve/http_server.hpp`, `engine_adapter.{hpp,cpp}`, `openai_api.cpp`):**
   - Add `std::string precision_overlay_path; std::string overlay_layers; bool overlay_keep_base_norms = false;` to `ServeLoadRequest`.
   - Support optional `"precision_overlay"`, `"overlay_layers"`, `"overlay_keep_base_norms"` fields on `POST /v1/load`.
   - Expose `"overlay"` (string, empty when none) on `GET /v1/decisions` (`ServeDecisionsSnapshot::overlay`), and set `stats.quant_format = loaded->weights.format_summary()`.

### 3.7 Diagnostic CPU Reference & Activation-Scale Ablation (`src/quant/ref_cpu.{hpp,cpp}`, `src/quant/glimmer_ref.{hpp,cpp}`)
1. **`src/quant/ref_cpu.{hpp,cpp}`:**
   - Extend `enum class QatMode { Naive, ExactSplit, A8Bf16, PerTokenA8Fp16 };`.
   - Implement `PerTokenA8Fp16` in `qat_matmul()`:
     - Per row `r`, compute `amax_row = max_{j in [0, K)} |bf(x[r, j])|`, `scale_row = from_f16(round_to_f16(amax_row / 127.0))`.
     - Quantize the entire row with `scale_row`: `act[j] = clamp(nearbyint(bf(x[r, j]) / scale_row), -127, 127)`.
     - Per 256-group `g`, accumulate `dot_g * scale_row * w_scale + bf(sum_g) * bf((offset + 8) * w_scale)`.
2. **`src/quant/glimmer_ref.{hpp,cpp}`:**
   - Add optional `const Manifest *overlay_donor = nullptr; PrecisionOverlaySpec overlay_spec{}; QatMode qat_mode = QatMode::A8Bf16;` to `GlimmerReference` so:
     - Mixed-precision GPU tests in `test_runner_b70.cpp` have an exact independent FP64 CPU oracle!
     - `ce-verify --abc` (or a small diagnostic flag `--ablate-qat-act` under `#if CE_ENABLE_TELEMETRY`) can compare `BF16` vs `QAT(A8Bf16)` vs `QAT(PerTokenA8Fp16)` vs `QAT(Naive)` on the same input.

### 3.8 Unit & Contract Tests (Host-Only + B70 GPU)
1. **Host-only unit tests (run locally without `ocloc`):**
   - `tests/test_loaders_and_ref.cpp`:
     - `PrecisionOverlaySpec::parse` valid cases: `"51"`, `"lm_head"`, `"51,lm_head"`, `"48-51,lm_head"`, `"0,51,lm_head"`, canonical coalescing (`"51,49,50,48,lm_head"` → `"48-51,lm_head"`).
     - `PrecisionOverlaySpec::parse` fail-closed negative controls: `""`, `"52"`, `"-1"`, `"51-48"`, `"51,51"`, `"48-51,50"`, `"lm_head,lm_head"`, `"embed"`, `"51,"`, `" 51"`, empty donor path, out-of-range for reduced `layer_count = 2`.
     - `ref_cpu::qat_matmul` test for `QatMode::PerTokenA8Fp16` verifying single row scale vs `A8Bf16` vs `Naive` on an outlier-channel vector.
   - `tests/test_prefix_cache.cpp`:
     - Extend `isolation()` with `different([](auto &fp) { fp.overlay_id = "donor1:EXL3:51,lm_head:donor_norms"; });`, verifying pure vs overlaid, donor1 vs donor2, `51` vs `51,lm_head`, and `donor_norms` vs `base_norms` ALL miss cleanly, while empty `overlay_id` reproduces exact existing BLAKE3 test vectors.
2. **B70 GPU contract tests (`tests/contract/test_runner_b70.cpp` + `tests/contract/runner_fixture.hpp`):**
   - Extend `Fixture` with a 2-layer constructor (`count = 2`, `V = 192`), creating a QAT base fixture + EXL3 donor fixture + BF16 donor fixture.
   - Test **Mixed QAT + EXL3** (Layer 0 QAT, Layer 1 EXL3, `lm_head` EXL3) and **Mixed QAT + BF16** (Layer 0 QAT, Layer 1 BF16, `lm_head` BF16):
     - Prefill logits match mixed `GlimmerReference` CPU oracle (`rel_l2 < 2e-6`, exact top-1 & top-64).
     - Decode step-by-step matches prefill bit-for-bit (`decode_step` == `prefill`).
     - Graph replay matches `--no-graph` direct execution bit-for-bit.
     - Diagnostic `TelemetryPlan::Verification` matches `TelemetryPlan::Production` bit-for-bit.
     - Fail-closed test: out-of-range overlay layer (`layer 2` on a 2-layer model) throws before GPU allocation.

---

## 4. 5-Gate Contract & Zero-Cost Verification Plan

Because the production mixed-precision path reuses Arclight's existing `QatLinearBackend` and `Exl3LinearBackend` kernels with **zero `.cl` edits**:

1. **5-Gate Hardware & Binary Audit (Both `release` and `diagnostic` presets on `compute-b70`):**
   - Build both presets cleanly with zero compiler warnings; run full `ctest --output-on-failure` (all host + B70 contract tests pass, including new mixed-layer tests).
   - Verify **21/21** embedded `.zebin` ELF SHA-256 hashes match bit-for-bit between `release` and `diagnostic` (and match Phase 6 hashes).
   - Confirm **`0 B` register spill** on every production kernel (only planted `contract_spill` reports `5,056 B`), SLM `≤ 128 KiB`, explicit `128`/`256` GRF audit.
   - Confirm zero telemetry symbols (`TapRecorder`, `LiveTap`, `Autobrane`) in `build/release/ce-verify` and `build/release/ce-serve` via `nm`.
2. **Full-Model Parity Gates on Winning Overlay Config (e.g., Config C1: `51,lm_head`):**
   - **Chunk parity (`16 / 3 / 1`):**
     ```bash
     "$v" --check-chunk-parity "$m-INT4" --precision-overlay "$m-exl3-5.0bpw" --overlay-layers 51,lm_head
     ```
     Must produce identical final FP32 logits and identical 8-token `token_sha256` across all 3 chunk widths.
   - **Graph vs Direct parity:**
     Run `--generate` with and without `--no-graph` at `max-tokens 32` and `256`; `token_sha256` must match bit-for-bit.
   - **Speculative exactness (`18/18`):**
     ```bash
     "$v" --check-spec-parity "$m-INT4" --precision-overlay "$m-exl3-5.0bpw" --overlay-layers 51,lm_head \
          --drafter "$r/DBlaze-P8" --max-tokens 64
     ```
     All 6 greedy (`W ∈ {7,15,23}` × copy off/on) and all 12 sampled `T=1` (`W ∈ {7,15,23}` × copy off/on × BestFirst/ZE) runs must match serial `token_sha256` bit-for-bit!
   - **Standby VRAM leak check (`ce-serve`):** Load with `--precision-overlay` + `--overlay-layers`, serve 1 request, call `POST /v1/unload`, verify Sysman VRAM returns to **0 B above idle**.

---

## 5. Exact Sequential B70 A/B Ablation & Acceptance Gate

### 5.1 Pre-Flight Hygiene on `compute-b70`
1. Confirm `xe-serve` is stopped, port `8000` is unused, and `/dev/dri/renderD*` has zero active clients (`fuser`, Sysman idle VRAM `~44 MB`).
2. Confirm all checkpoints exist on disk under `r=$HOME/llm/models/muse-glimmer`:
   - `m=$r/Muse-Glimmer-1.5-30B` → `$m-INT4`, `$m-exl3-5.0bpw`, `$m-exl3-6.0bpw`, `$m-BF16`, `$r/DBlaze-P8`, and the Phase 3.4 BF16 gold directory (`gold`).
3. **Pre-flight norm & bit-width audit (10 seconds, zero GPU load):**
   - Inspect per-tensor bpw of Block 51 and `lm_head` in `$m-exl3-5.0bpw` (confirm exact trellis bit rates).
   - Compare `BLAKE3` and L2 distance of `layers.51.*layernorm.weight` and `model.language_model.norm.weight` between `$m-INT4` and `$m-BF16` / `$m-exl3-5.0bpw` to quantify whether QAT moved the norm weights!

### 5.2 Step 0 — Activation-Scale Recipe Ablation (Per-Group-256 vs Per-Token FP16 vs Unquantized)
Run the diagnostic CPU reference comparison (`ref_cpu::GlimmerReference` on BOS + `"Hello"` and fixed Layer-51 input) comparing:
- `QatMode::A8Bf16` (current engine: per-group-256 FP32 scales)
- `QatMode::PerTokenA8Fp16` (Meta official recipe: per-token FP16 scale)
- `QatMode::Naive` (unquantized activations × exact QAT weights)

Record `KL(BF16 ‖ candidate)` and `rel_l2` for all three in the receipt. This settles the Phase 4 recipe caveat with data:
- If `KL(A8Bf16) <= KL(PerTokenA8Fp16)`: per-group-256 is strictly better or neutral; keep production `qat_quant_g256` unchanged.
- If `KL(PerTokenA8Fp16) << KL(A8Bf16)` by `> 20%`: flag per-token FP16 activation quantization as a separate follow-up kernel optimization (`Opt-6b`)!

### 5.3 Sequential B70 Benchmark Matrix

Run **sequentially** (never in parallel on the GPU), re-checking GPU idle state between configs, recording all sensor fields (`gpu_mhz`, `power_w`, `temp_c`, `vram_c`, `peak_vram_bytes`, `tokens_per_s_pooled`, `tokens_per_s_median`, `tau`, `draft_ms`, `verify_ms`, `commit_ms`, `token_sha256`):

| Step | Config | Overlay Flags | Measurements |
|---:|---|---|---|
| 1 | **Baseline: Pure Meta INT4 QAT** | *(none)* | Reuse/spot-check Phase 4/6 baseline (`KL=0.016319`, `2/4`, Autobrane `Δ=0.02412`, W23 `144.29` / `135.46`) |
| 2 | **Config A1: QAT + EXL3-5.0 Block 51** | `--precision-overlay $m-exl3-5.0bpw --overlay-layers 51` | Shootout (4-domain KL + greedy) + Autobrane `[14,15,19,51]` + W23 DBlaze-P8 (`T=0, T=1`) |
| 3 | **Config B1: QAT + EXL3-6.0 `lm_head`** | `--precision-overlay $m-exl3-5.0bpw --overlay-layers lm_head` | Shootout (4-domain KL + greedy) + W23 DBlaze-P8 (`T=0, T=1`) *(Autobrane unchanged vs Base since tapped before `lm_head`)* |
| 4 | **Config C1: QAT + EXL3-5.0 Block 51 + EXL3-6.0 `lm_head`** | `--precision-overlay $m-exl3-5.0bpw --overlay-layers 51,lm_head` | Shootout + Autobrane + W23 DBlaze-P8 (`T=0, T=1`) + Parity gates (§4) |
| 5 | **Config C1-norms (if norms differ in §5.1)** | Same as C1 + `--overlay-keep-base-norms` | Shootout + Autobrane (isolates donor vs base norm effect) |
| 6 | **Config C2 (conditional): QAT + EXL3-5.0 Blocks `48-51` + `lm_head`** | `--precision-overlay $m-exl3-5.0bpw --overlay-layers 48-51,lm_head` | Run if C1 KL `> 0.008` or `< 4/4` greedy: Shootout + Autobrane + W23 DBlaze-P8 |
| 7 | **Config C3 (diagnostic upper bound): QAT + BF16 Block 51 + `lm_head`** | `--precision-overlay $m-BF16 --overlay-layers 51,lm_head` | Shootout + Autobrane only (no W23 speed gate; separates EXL3 5/6 residual from layers `0..50` QAT drift) |
| 8 | **Reference: Pure EXL3 5.0** | *(none)* | Phase 4/6 reference (`KL=0.001535`, `4/4`, Autobrane `Δ=0.00193`, W23 `108.98` / `88.12`) |

#### Exact Reproduction Commands Template
```bash
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B
d=build/diagnostic/ce-verify
v=build/release/ce-verify
# 1. 4-domain BF16 KL + Greedy Exactness (diagnostic)
"$d" --shootout --qat "$m-INT4" --precision-overlay "$m-exl3-5.0bpw" \
     --overlay-layers "$SPEC" --reference "$gold" --output "out-$TAG"
# 2. Frozen BF16 Autobrane [14, 15, 19, 51] (diagnostic)
"$d" --autobrane --bf16 "$m-BF16" --qat "$m-INT4" --quant "$m-exl3-5.0bpw" \
     --precision-overlay "$m-exl3-5.0bpw" --overlay-layers "$SPEC" > "autobrane-$TAG.json"
# 3. 4-domain W=23 DBlaze-P8 Decode Speed (release, same 4 Phase-4 prompts, BF16 KV, T=0 & T=1)
"$v" --bench-spec "$m-INT4" --precision-overlay "$m-exl3-5.0bpw" \
     --overlay-layers "$SPEC" --drafter "$r/DBlaze-P8" --warmup --kv bf16 \
     --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95 < trials-w23.txt
```

Publish all measured receipts to `docs/benchmarks/opt6-block51-mixed-precision.json` and `docs/benchmarks/opt6-block51-mixed-precision.md`.

### 5.4 Quantitative Acceptance Gate & Scientific Decision Tree

**Ship Gate (for promoting an EXL3 overlay as the recommended high-quality QAT profile):**
1. **Quality Recovery:**
   - Mean 4-domain KL reduced by **`≥ 25%`** vs pure Meta INT4 QAT (`0.016319 → ≤ 0.01224`, target `≤ 0.0080`), **AND**
   - Either greedy exactness improves (`2/4 → ≥ 3/4`) **OR** Block-51 Autobrane `Mean abs Δ` drops by **`≥ 30%`** (`0.02412 → ≤ 0.01688`) with `CKA ≥ 0.996`.
2. **Speed Budget:**
   - Pooled W23 DBlaze-P8 decode overhead **`< 5.0%`** vs pure Meta INT4 QAT (`≥ 137.1 tok/s` greedy vs `144.29`; `≥ 128.7 tok/s` `T=1` vs `135.46`).
3. **VRAM Budget:**
   - Peak VRAM delta **`< +1.0 GiB`** vs pure Meta INT4 QAT (`≤ 16.33 GiB` decode-only; `≤ 18.22 GiB` with DBlaze-P8).
4. **Exactness & Zero-Cost Isolation:**
   - `18/18` `--check-spec-parity`, `3/3` `--check-chunk-parity`, graph == direct `token_sha256`, `21/21` `.zebin` hashes unchanged, `0 B` spill, zero telemetry symbols in `release`, and `0 B` above idle on `ce-serve` unload.

**Explicit Scientific Pivot Rule (if H4 Cross-Checkpoint Trajectory Shift Occurs):**
- If **A1/C1/C3** show *higher* KL than pure Meta INT4 QAT (proving QAT/QAD fine-tuning shifted Block 50's residual manifold enough that splicing pre-QAT Block 51 causes cross-checkpoint impedance mismatch):
  1. Check **B1** (`lm_head`-only EXL3 6.0) and **C1-norms** (`--overlay-keep-base-norms`).
  2. If cross-checkpoint splicing from pre-QAT BF16/EXL3 onto Meta QAT does not beat pure QAT, **do NOT force-ship a regressive overlay**; keep the clean, zero-cost `--precision-overlay` infrastructure (which immediately unlocks **EXL3 4.0 + EXL3 6.0** mixed-bpw overlays on the *same* BF16-derived checkpoint family with zero trajectory mismatch!) and record the exact empirical diagnosis in `docs/benchmarks/opt6-block51-mixed-precision.md`.
