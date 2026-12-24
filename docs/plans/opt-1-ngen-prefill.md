# Opt-1: High-Throughput `dpas.s8.s4` Prefill GEMM Blueprint (`FRAC_Q4_256` on BMG-G31)

**Target Hardware:** Intel Arc Pro B70 (`BMG-G31`, `deviceId = 0xe223`, 32 Xe2 cores / 256 XVEs, 24 MiB L2, 128 KiB SLM/Xe-core, 32 GiB VRAM, `605.0 GB/s` measured DRAM BW, `361.6 TOPS` peak `s8×s4` DPAS @ 2,758 MHz, 275 W TDP)  
**Target Model:** Meta Muse Glimmer 1.5 30B (`FRAC_Q4_256`, `gs=256`, 4.125 bpw)  
**Goal:** Push raw `qat_gemm` from `152.5 TOPS` → **`≥ 220–265 TOPS`**, eliminate `qat_quant_g256` store amplification, lift 4K QAT prefill from `1,778 tok/s` → **`2,250–2,650 tok/s`** (with a clear path to `2,700–3,000 tok/s` once Opt-2/Opt-3 optimize prefill attention and seams), with **bit-identical (`memcmp == 0`) parity** against `qat_gemv` (`M = 1..32`) and **zero decode regression**.

---

## 1. Measured Gap Analysis & Roofline Math

### 1.1 Hardware Ceilings vs. Measured Baseline (`p0-roofline.json`, `p2-linear-kernels.md`, `p4-speculative.md`)

| Metric | Measured Baseline | Hardware Ceiling (BMG-G31) | Utilization | Source |
|---|---:|---:|---:|---|
| Peak `dpas.s8.s4` (`8×16×32`, 256 XVEs) | `361.59 TOPS` (`2758 MHz`, `275.1 W`) | `367.00 TOPS` @ `2800 MHz` (`512 OPs/cyc/XVE`) | `98.5%` | `docs/benchmarks/p0-roofline.json` |
| Sustained `s8×s4` GEMM under 275 W cap | — | `~279–308 TOPS` (`2670–2760 MHz` power-throttled) | — | `docs/research/inspiration-b-line.md` |
| `qat_gemm` Raw (`M=512, N=19968, K=6656`) | **`152.45 TOPS`** (`0.893 ms`, `2704 MHz`, `293.9 W`) | `354.4 TOPS` @ `2704 MHz` | **`43.0%`** | `docs/benchmarks/p2-linear-kernels.md` |
| `qat_gemm` Full E2E (`M=512, N=19968`) | **`143.98 TOPS`** (`0.945 ms`) | `354.4 TOPS` | **`40.6%`** | `docs/benchmarks/p2-linear-kernels.md` |
| `qat_gemm` Raw (`M=2048, N=19968, K=6656`) | **`148.27 TOPS`** (`3.672 ms`, `2672 MHz`, `289.8 W`) | `350.2 TOPS` @ `2672 MHz` | **`42.3%`** | `docs/benchmarks/p2-linear-kernels.md` |
| `qat_gemm` Raw (`M=128, N=19968, K=6656`) | **`74.39 TOPS`** (`0.457 ms`, `2800 MHz`, `199.8 W`) | `367.0 TOPS` (DRAM floor `0.110 ms`) | **`20.3%`** | `docs/benchmarks/p2-linear-kernels.md` |
| `qat_gemm` Raw / Full (`M=512, N=8704`) | **`136.79` / `122.62 TOPS`** (`0.434 / 0.484 ms`) | `365.4 TOPS` @ `2788 MHz` | **`37.4%` / `33.6%`** | `docs/benchmarks/p2-linear-kernels.md` |
| 4K QAT Prefill (4 × 1,024-tok chunks) | **`1,777.78 tok/s`** (`2,304.0 ms`, `2783 MHz`, `271.0 W`) | `5,266 tok/s` linear-only @ `279 TOPS` | `33.8%` | `docs/benchmarks/p4-speculative.md` |
| 16K QAT Prefill (16 × 1,024-tok chunks) | **`1,379.06 tok/s`** (`11,880.6 ms`, `2783 MHz`, `271.3 W`) | — | — | `docs/benchmarks/p4-speculative.md` |

### 1.2 Exact Root-Cause Audit of Current Kernels (`src/kernels/opencl/qat_gemm.cl` & `qat_gemv.cl`)

Inspecting `src/kernels/opencl/qat_gemm.cl` (lines 1–63) and `qat_quant_g256` (`src/kernels/opencl/qat_gemv.cl:8–37`) exposes **seven concrete bottlenecks**:

1. **Wrong Operand Staged in SLM & Skewed `128 × 64` WG Tile (`qat_gemm.cl:9–38`):**
   - Current WG is `128 × 64` (`4 M-SGs × 2 N-SGs`, 8 SGs = 128 WI, `32 × 32` per SG).
   - Per group `g` (`K = 256`), **`A` is `32 KiB`** (`128 × 256` int8) while **`B` is only `8 KiB`** (`64 × 256` int4). Yet `qat_gemm.cl` stages the tiny `8 KiB` `B` in SLM and leaves the `32 KiB` `A` unshared across only 2 N-SGs (`2×` A reuse vs `4×` B reuse), issuing **32 global `short8` loads of `A` per SG per group** inside the innermost `k = 0..7` loop!
   - WG arithmetic intensity is only `4.194M OPs / 40 KiB = 104.9 OPs/B` (vs `174.8 OPs/B` for `64 × 256` or `128 × 128`).
2. **Zero Software Pipelining Across Groups (`stage[2]` Is Not Prefetched, `qat_gemm.cl:18–24`):**
   - `stage[2]` only eliminates a trailing barrier; on every group `g`, `qat_gemm.cl` loads `weights` from global memory, writes to `stage[g%2]`, and **immediately stalls at `barrier(CLK_LOCAL_MEM_FENCE)`** before starting DPAS.
   - At `M = 128` (`height = 1` M-tile → zero L2 reuse of weights across M-tiles), every single group `g = 0..25` exposes full DRAM latency (~300–400 cycles) at the barrier. Result: power collapses to `199.8 W` (GPU starving on stalls) and throughput craters to **`74.4 TOPS` (`0.457 ms`)** despite only `0.110 ms` of DRAM traffic!
3. **Uncoalesced 8× Redundant `act_scale`/`rs` Global Gathers Every Group (`qat_gemm.cl:41–55`):**
   - `act_scale` and `rs` are stored row-major `[M, groups]`. Line 46 computes `idx = min(start + t/2*16 + lane, M-1) * groups + g` — stride **`groups` (`26` floats = `104 B`, or `78` floats = `312 B` for `down_proj`)** across the 16 lanes! Every lane hits a **separate 64-byte cache line** (16-way scattered gather).
   - Worse, line 46 sits **inside `for (j = 0; j < 2)` AND `for (t = 0; t < 4)`**, reloading the exact same `t/2` rows up to `4×` unless IGC fully CSEs across loop nests!
4. **Serialized Per-Group Epilogue Stalls XMX (`qat_gemm.cl:41–55`):**
   - Each group `g` runs only `64` DPASes (`8 k × 2 j × 4 t = 1,024` XMX cycles per SG).
   - Immediately after `k = 0..7`, XMX sits **100% idle** while the SG executes global loads of `scales`/`corr`/`act_scale`/`rs`, **128 `sub_group_broadcast` instructions**, `64` `int32→fp32` conversions, `64` multiplies, and `128` FMAs (`~450–600` cycles serialized after `1,024` XMX cycles → caps steady-state MFU around `~43%`, matching the measured `152.5 / 354.4 = 43.0%`!).
5. **Unpipelined Global `A` Loads Inside Inner `k = 0..7` Loop (`qat_gemm.cl:29–38`):**
   - `frag[0..3]` is loaded directly from global memory at the start of each `k`-step right before `dpas(frag[t], b, dot)` with no double-buffering across `k` or `g`.
6. **Suboptimal `M`-Tile Count for `GM = 8` L2 Swizzle (`BM = 128`):**
   - At `M = 128`: `height = 1` (zero weight L2 reuse).
   - At `M = 512`: `height = 4` (only half of `GM = 8` weight reuse).
   - At `M = 1024, K = 19968` (`down_proj`): `GM = 8` spans `1,024` rows of `A` = `20.45 MiB`, nearly evicting BMG-G31's entire `24 MiB` L2 cache.
   - Switching to **`BM = 64, BN = 256`** cuts the `GM = 8` `A`-band in half (`3.41 MiB` for `K=6656`, `10.22 MiB` for `K=19968`), doubles weight L2 reuse at `M=128` (`2×`) and `M=512` (`8×`), and avoids 50% wasted compute at `M=64`.
7. **8× Write Amplification in `qat_quant_g256` (`src/kernels/opencl/qat_gemv.cl:35`):**
   - Line 35 executes `a[(((row/8*groups + g)*8 + i)*16 + lane)*8 + row%8] = as_short(q);`.
   - Each of the 16 lanes writes a **2-byte `short` at stride `16 bytes`**, scattering 32 bytes across 4 cache lines per store!
   - Measured in `p2-linear-kernels.md` (`M=2048, N=8704`): `Full - Raw = 1.906 - 1.683 = 0.223 ms` for `40.9 MB` of I/O = **`183 GB/s` (30% of DRAM BW)**. Across 4K prefill (52 layers × 4 quant calls), this wastes **`~128 ms`** (`~5.5%` of total 4K wall time).

### 1.3 End-to-End 4K & 16K Prefill Amdahl's Law Projection

Muse Glimmer 1.5 30B active linear FLOPs across 52 layers (prefill chunk `M = 1024`; `lm_head` runs only `M = 1`):
- `qkvg4` (`8704 × 6656`): `115.87 MFLOPs/tok` (`11.9%`)
- `o_proj` (`6656 × 4096`): `54.53 MFLOPs/tok` (`5.6%`)
- `mlp_gu4` (`39936 × 6656`): `531.63 MFLOPs/tok` (`54.9%`)
- `down_proj` (`6656 × 19968`): `265.81 MFLOPs/tok` (`27.5%`)
- **Total:** `50.3275 GFLOPs/tok` → **`206.14 TFLOPs`** for 4K prefill (`824.57 TFLOPs` for 16K).

Decomposing the measured baseline (`2,304.0 ms` at 4K = `0.5625 ms/tok`; `11,880.6 ms` at 16K = `0.7251 ms/tok`):
- Raw `qat_gemm` (`~145 TOPS` shape-weighted): **`~1,422 ms`** (`61.7%` of 4K)
- `qat_quant_g256`: **`~128 ms`** (`5.6%` of 4K)
- Attention (39 SWA-2048 + 13 Global): **`~410 ms`** at 4K (`~17.8%`), growing to **`~4,300 ms`** at 16K
- Seams (norms, residual, gate, SwiGLU, QK prep): **`~344 ms`** at 4K (`~14.9%`)

| Scenario | Effective Raw `qat_gemm` | `qat_quant` (4K) | Non-Linear (4K) | Projected 4K Time | Projected 4K tok/s | Projected 16K tok/s |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (current)** | `145 TOPS` | `128 ms` | `754 ms` | `2,304 ms` | **`1,778`** | **`1,379`** |
| **Opt-1 Minimum Gate** | `220 TOPS` | `45 ms` | `754 ms` | `1,736 ms` | **`2,360`** (`+32.7%`) | **`1,680`** (`+21.8%`) |
| **Opt-1 Target** | `250 TOPS` | `45 ms` | `754 ms` | `1,624 ms` | **`2,522`** (`+41.9%`) | **`1,760`** (`+27.6%`) |
| **Opt-1 Stretch (275 W roof)** | `275 TOPS` | `40 ms` | `754 ms` | `1,544 ms` | **`2,653`** (`+49.2%`) | **`1,825`** (`+32.3%`) |
| *Opt-1 + future Opt-2/3 (fused seams + FA)* | `275 TOPS` | `0 ms` (fused) | `~620 ms` | `~1,370 ms` | *`~2,990`* | *`~2,150+`* |

> **Architect's Note:** Opt-1 alone comfortably delivers **`2,250–2,650 tok/s`** at 4K. Reaching `2,800–3,000 tok/s` is Amdahl-bounded by the `~754 ms` of attention + unfused seams, which belong to follow-on Opt-2 (prefill FA) and Opt-3 (fused `norm/gate/swiglu + qat_quant_g256`).

---

## 2. Design Trade-Off: Vendored `ngen` (Path A) vs. Optimized Xe2 OpenCL (Path B)

### 2.1 Critical Invariant Discovery: Bit-Exact Row-Invariance with `qat_gemv.cl`

`tests/contract/test_qat_b70.cpp:226–238` enforces:
```cpp
ensure(!std::memcmp(y.data(), full.data(), y.size() * 4), "row count changed output bits");
```
across **`M ∈ {1025, 512, 128, 65, 64, 63, 33, 32, ..., 1}`**!  
Both `qat_gemv.cl:82` and `qat_gemm.cl:51` execute:
```opencl
acc[j][t][r] += (float)dot[j][t][r] * (scale * sw) + rowsum * c;
```
in ascending `g = 0, 1, ..., groups - 1` order. Preserving this exact FP32 contraction order guarantees:
1. **`test_qat_b70` passes unmodified** (100% bit-exact between `M=1..32` decode and `M=33..2048` prefill).
2. **Existing 4K and 16K prefill `token_sha256` hashes match bit-for-bit** (`f0add6bf19ea...` at 4K, `f8f10442a6ad...` at 16K).

### 2.2 Side-by-Side Architecture Comparison

| Criterion | **Path A: Vendored Build-Time `ngen`** | **Path B: Optimized Xe2 OpenCL C 3.0 (`ocloc`)** |
|---|---|---|
| **Dependencies & Footprint** | Must vendor ~30 Apache-2.0 headers (`~30k` LOC) from `oneapi-src/oneDNN` (`src/gpu/intel/jit/ngen/` at `>= v3.11` for BMG-G31) into `third_party/ngen/`, plus a new host C++17 codegen binary + CMake wiring. | **Zero external dependencies.** Uses existing `ce_add_ocloc_kernel` + `ocloc_embed.cmake` + `audit-phase2.sh` unchanged. |
| **Local Non-`ocloc` Builds** | Must guard host generator or check in prebuilt blobs; adds cross-host build complexity. | **100% unaffected** (`CE_HAS_OCLOC=OFF` skips `.cl` compilation cleanly as today). |
| **NEO `26.44` `.zebin` ELF Compatibility** | `ngen::ELFCodeGenerator<HW::Xe2>` must emit exact BMG-G31 (`0xe223`) `PT_NOTE` IP version, `e_flags`, `SHT_ZEBIN_ZEINFO` (`0xff000011`) fields, and valid Xe2 SWSB annotations. Any mismatch triggers `ZE_RESULT_ERROR_INVALID_NATIVE_BINARY` or GPU hang (`DRM_XE_EXEC_QUEUE_BAN`). | **Guaranteed compatible** — compiled by `compute-b70`'s own `ocloc`; `ocloc_embed.cmake` already parses `.ze_info` and enforces `grf_count == 256`, `spill_size == 0`, `slm_size <= 131072`. |
| **Control Over `cr0`, `block_2d`, `b3`, `GM=8`, Dual-Issue** | Full ISA control: `cr0 |= 0x14C0`, native `block_2d` loads/prefetches, explicit 3-buffer B rotation (`b3`), exact dual-issue FPU+XMX interleaving, zero IGC surprises. | `GM=8` swizzle, double-buffered SLM, register-pipelined `A`/`B`, and `k==0` FPU+XMX fold are trivial in OpenCL C. `repack_qat` & `qat_quant_g256` **already store `weights` and `a` in DPAS-native 256 B unit-stride tile order**, so `block_2d` transpose loads aren't even needed (`d32x4` already hits `601.5 GB/s`!). Optional `cl_intel_subgroup_2d_block_io` prefetch can be layered directly. |
| **Bit-Exactness vs `qat_gemv.cl`** | High friction: must reverse-engineer IGC's exact FMA contraction of `acc += (float)dot * (sa * sw) + rs * c` in assembly. | **Automatic (`memcmp == 0`)** — identical IGC backend compiles the identical C expression. |
| **Existing Weight Layout Compatibility** | Can reuse `repack_qat` layout (no `block_2d` needed) OR require a 2nd `[K, N]` layout (unacceptable VRAM cost or decode rewrite). | **100% reuses `repack_qat.cl` & `qat_gemv.cl`** — zero extra VRAM, zero `M=1..32` decode risk. |
| **Peak Raw GEMM Upside** | **`260–295 TOPS`** (275 W TDP roof). | **`220–270 TOPS`** (`65–76%` peak XMX, `80–95%` of 275 W sustained roof). |
| **Single-Worktree Risk for Codex** | **HIGH** (600–900 LOC hand-assembled Xe2 ISA + SWSB + `.zebin` ELF debug without interactive GPU debugger). | **LOW** (~120 LOC OpenCL C, deterministic `ocloc` spill/SLM enforcement, rapid A/B on `compute-b70`). |

### 2.3 Verdict: **Primary Plan = Path B (Optimized Xe2 OpenCL C 3.0)**, with Explicit Fallback Trigger to Path A

- **Primary Plan:** Implement **Path B** across a tight 2-stage tuning ladder (**B-1 Core Redesign** → **B-2 Dual-Issue `k==0` Fold & L2 Prefetch / Tile Ablation**) inside `src/kernels/opencl/qat_gemm.cl`, plus the coalesced `qat_quant_g256_prefill` kernel.
- **Explicit Fallback Trigger to Path A (`ngen`):** Activate Path A **only if**, after completing **B-1 and B-2** on `compute-b70`:
  1. `ce-bench --phase2` `FRAC_Q4_256` (`N=19968, K=6656`) measures **`< 220 TOPS` raw GEMM** at `M = 512` and `M = 2048`, **AND**
  2. `ocloc` disassembly (`iga64` / `-dump_asm`) confirms IGC is failing to overlap `dpas` with `mad`/loads (e.g., serialized SWSB `@1` waits before every `dpas` or unwanted register spills).
- **Path A Contingency Blueprint (Only If Triggered):**
  - Pin Apache-2.0 `oneapi-src/oneDNN` (`v3.11.x` matching B-Line's BMG-G31 support) and vendor **only** `src/gpu/intel/jit/ngen/` (`ngen.hpp`, `ngen_core.hpp`, `ngen_elf.hpp`, `ngen_interface.hpp`, `ngen_registers.hpp`, `ngen_pseudo.hpp`, `ngen_auto_swsb.hpp`, `ngen_utils.hpp`, `npack/*`) into `third_party/ngen/`.
  - Build a host C++17 generator `tools/xpu/qat_gemm_ngen.cpp` (`CE_HAS_OCLOC`-gated or standalone C++17 host tool outputting `ce::xpu::OclocBinary`) subclassing `ngen::ELFCodeGenerator<ngen::HW::Xe2>` with `or_(1, cr0[0], cr0[0], 0x14C0)` (IEEE RNE + denormals), `GM=8` packet grid, `64 × 256` WG (`2 × 8` SGs), 3-buffer `b3` B rotation, explicit FPU+XMX dual-issue folding matching IGC's exact FP32 `mad`/`add` contraction from `qat_gemv.cl` disassembly, and pass the emitted `.zebin` through the exact same `.ze_info` validator in `cmake/ocloc_embed.cmake`.

---

## 3. Exact File-by-File Implementation Spec (Path B)

### 3.1 Files Touched (Minimal Surface Area)

| File | Action | Purpose |
|---|---|---|
| `src/kernels/opencl/qat_gemm.cl` | **Rewrite** | New `64 × 256` software-pipelined `qat_gemm` + coalesced-store `qat_quant_g256_prefill` |
| `src/quant/qat_backend.hpp` | **Edit** | Export shared constants (`gemm_tile_m = 64`, `gemm_tile_n = 256`, `gemm_wg_size = 256`) |
| `src/quant/qat_backend.cpp` | **Edit** | Bind `qat_quant_g256_prefill` & updated `qat_gemm` (`width = 256`); dispatch `M > 32` cleanly |
| `apps/bench/bench_phase2.cpp` | **Edit** | Use `QatLinearBackend::gemm_tile_m/n/wg_size` & `qat_quant_g256_prefill` for `M > 32` |
| `CMakeLists.txt` | **Edit** | Pass `-cl-fp32-correctly-rounded-divide-sqrt` to `qat_gemm` (for `qat_quant_g256_prefill` exactness) |
| `tests/contract/test_qat_b70.cpp` | **Edit** | Add explicit Gate 1–5 coverage for `qat_quant_g256_prefill` + `N=202048`/`N=6656`/`M=33..1025` edges + planted controls |

> **Untouched Files (Zero Decode Risk):** `src/kernels/opencl/repack_qat.cl`, `src/kernels/opencl/qat_gemv.cl`, `src/model/glimmer_weights.cpp`, `src/model/glimmer_runner.cpp`, `scripts/audit-phase2.sh`.

---

### 3.2 Kernel 1: `qat_gemm` (`src/kernels/opencl/qat_gemm.cl`)

#### Tile Geometry & Hardware Resource Budget (BMG-G31)
- **Workgroup tile:** **`BM = 64, BN = 256, BK = 256`** (1 Meta QAT group per K-iteration)
- **Workgroup size:** `reqd_work_group_size(256, 1, 1)` = **16 SIMD16 subgroups** (`2 M-SGs × 8 N-SGs`)
  - `sg = get_local_id(0) >> 4` (`0..15`), `lane = get_sub_group_local_id()` (`0..15`)
  - `sg_m = sg >> 3` (`0..1`), `sg_n = sg & 7` (`0..7`)
- **Per-subgroup register tile:** **`32 × 32`** (`4 M-tiles × 2 N-tiles` of `8 × 16` `dpas.s8.s4`)
- **L2 Swizzle (`GM = 8`):**
  ```opencl
  uint num_m = (M + 63u) >> 6;
  uint num_n = (N + 255u) >> 8;
  uint id = get_group_id(0);
  uint band = id / (8u * num_n);
  uint first_m = band * 8u;
  uint height = min(8u, num_m - first_m);
  uint rem = id - band * (8u * num_n);
  uint tile_m = first_m + (rem % height);
  uint tile_n = rem / height;
  uint row_base = tile_m * 64u;
  uint col_base = tile_n * 256u;
  ```
- **SLM Allocation (`33,792 B ≤ 65,536 B` gate & `≤ 128 KiB` HW → 2 WGs/Xe2-core = 100% occupancy = 32 SGs/Xe-core + `190 KiB` L1 cache!):**
  ```opencl
  local short8 stage_a[2][8 * 8 * 16]; // 2 * 16,384 B = 32,768 B (A tile: 8 row-tiles x 8 k-steps x 16 lanes)
  local float  stage_sa[2][64];        // 2 * 256 B = 512 B (pre-loaded act_scale)
  local float  stage_rs[2][64];        // 2 * 256 B = 512 B (pre-converted FP32 rowsum)
  ```
- **Register Budget (256-GRF Mode, 1 GRF = 64 B on Xe2):**
  - `float8 acc[2][4]` = `64 GRFs`
  - `int8 dot[2][4]` = `64 GRFs`
  - `short8 frag[4]` (active SLM A slice) = `16 GRFs`
  - `short8 next_a[4]` (pipelined global A prefetch for `g + 1`) = `16 GRFs`
  - `int4 b0, b1, b0_next, b1_next` (pipelined global B for `k` & `k + 1`) = `16 GRFs`
  - `sw0, c0, sw1, c1, next_sw0, next_c0, next_sw1, next_c1, next_sa, next_rs` = `10 GRFs`
  - Address/index temporaries = `~16–24 GRFs`
  - **Total: `~202–210 GRFs / 256 GRFs` → `0 B` spill with ~46 GRFs of safety margin.**

#### Exact Execution Flow (Step B-1 Core Kernel)

1. **Cooperative A + Metadata Load Coordinates (16 SGs load `16 KiB` A + `64` rows metadata = `4 short8` + `4` scalars per SG):**
   - `uint a_t = sg >> 1;` (`0..7`), `uint a_k0 = (sg & 1u) * 4u;` (`0` or `4`)
   - `uint src_a_t = min(tile_m * 8u + a_t, (M - 1u) >> 3);`
   - `uint r_local = sg * 4u + lane;` (active for `lane < 4u`, covers all `0..63`)
   - `uint r_global = min(row_base + r_local, M - 1u);`
   - `uint n_max = (N >> 4) - 1u;`
   - `uint n0 = min(tile_n * 16u + sg_n * 2u, n_max);`
   - `uint n1 = min(tile_n * 16u + sg_n * 2u + 1u, n_max);`
   - Precompute base offsets:
     - `uint a_base = (src_a_t * groups) * 8u;`
     - `uint b0_base = n0 * groups * 8u;`, `uint b1_base = n1 * groups * 8u;`
     - `uint meta0_base = n0 * groups;`, `uint meta1_base = n1 * groups;`

2. **Prologue (`g = 0`):**
   - Load `g = 0` `A` (`4` contiguous `short8`s) straight into `stage_a[0][(a_t * 8u + a_k0 + i) * 16u + lane]`.
   - If `lane < 4u`: load `stage_sa[0][r_local] = act_scale[r_global * groups];` and `stage_rs[0][r_local] = as_float((uint)rs[r_global * groups] << 16);`.
   - Load `sw0, c0, sw1, c1` for `g = 0`.
   - Preload `k = 0` B-fragments: `b0 = weights[(b0_base) * 16u + lane];`, `b1 = weights[(b1_base) * 16u + lane];`.
   - `barrier(CLK_LOCAL_MEM_FENCE);`

3. **Software-Pipelined Main Loop (`#pragma unroll 1 for (uint g = 0; g < groups; ++g)`):**
   - `uint cur = g & 1u, nxt = cur ^ 1u;`
   - `uint g_next = min(g + 1u, groups - 1u);`
   - **Async Global Prefetch into Registers for `g_next` (overlapped with 64 DPASes below!):**
     ```opencl
     short8 next_a[4];
     #pragma unroll
     for (uint i = 0; i < 4u; ++i)
         next_a[i] = a[(a_base + g_next * 8u + a_k0 + i) * 16u + lane];
     float next_sa = 0.0f, next_rs = 0.0f;
     if (lane < 4u) {
         uint idx = r_global * groups + g_next;
         next_sa = act_scale[idx];
         next_rs = as_float((uint)rs[idx] << 16);
     }
     uint m0 = (meta0_base + g_next) * 16u + lane;
     uint m1 = (meta1_base + g_next) * 16u + lane;
     float next_sw0 = convert_float(scales[m0]), next_c0 = as_float((uint)corr[m0] << 16);
     float next_sw1 = convert_float(scales[m1]), next_c1 = as_float((uint)corr[m1] << 16);
     ```
   - **Inner `k = 0..7` DPAS Loop (SLM `A`, Register-Pipelined `B` from L1/L2):**
     ```opencl
     int8 dot[2][4] = {0};
     #pragma unroll 8
     for (uint k = 0; k < 8u; ++k) {
         short8 frag[4];
         #pragma unroll
         for (uint t = 0; t < 4u; ++t)
             frag[t] = stage_a[cur][((sg_m * 4u + t) * 8u + k) * 16u + lane];
         uint next_bk = (k < 7u) ? (g * 8u + k + 1u) : (g_next * 8u);
         int4 b0_next = weights[(b0_base + next_bk) * 16u + lane];
         int4 b1_next = weights[(b1_base + next_bk) * 16u + lane];
         #pragma unroll
         for (uint t = 0; t < 4u; ++t)
             dot[0][t] = intel_sub_group_i8_i4_matrix_mad_k32(frag[t], b0, dot[0][t]);
         #pragma unroll
         for (uint t = 0; t < 4u; ++t)
             dot[1][t] = intel_sub_group_i8_i4_matrix_mad_k32(frag[t], b1, dot[1][t]);
         b0 = b0_next;
         b1 = b1_next;
     }
     ```
   - **Zero-Broadcast SLM-Backed Per-Group Fold (Exact Bit-Parity Expression!):**
     ```opencl
     #pragma unroll
     for (uint t = 0; t < 4u; ++t) {
         #pragma unroll
         for (uint r = 0; r < 8u; ++r) {
             float sa = stage_sa[cur][sg_m * 32u + t * 8u + r];
             float rowsum = stage_rs[cur][sg_m * 32u + t * 8u + r];
             acc[0][t][r] += (float)dot[0][t][r] * (sa * sw0) + rowsum * c0;
             acc[1][t][r] += (float)dot[1][t][r] * (sa * sw1) + rowsum * c1;
         }
     }
     ```
   - **Commit `next_a` & Metadata to `stage[nxt]` + Single Race-Free Barrier:**
     ```opencl
     #pragma unroll
     for (uint i = 0; i < 4u; ++i)
         stage_a[nxt][(a_t * 8u + a_k0 + i) * 16u + lane] = next_a[i];
     if (lane < 4u) {
         stage_sa[nxt][r_local] = next_sa;
         stage_rs[nxt][r_local] = next_rs;
     }
     sw0 = next_sw0; c0 = next_c0; sw1 = next_sw1; c1 = next_c1;
     barrier(CLK_LOCAL_MEM_FENCE);
     ```

4. **Coalesced Epilogue Store (`y[M, N]`):**
   ```opencl
   uint col0 = col_base + sg_n * 32u + lane;
   uint col1 = col0 + 16u;
   uint start = row_base + sg_m * 32u;
   #pragma unroll
   for (uint t = 0; t < 4u; ++t) {
       #pragma unroll
       for (uint r = 0; r < 8u; ++r) {
           uint row = start + t * 8u + r;
           if (row < M) {
               if (col0 < N) y[row * N + col0] = acc[0][t][r];
               if (col1 < N) y[row * N + col1] = acc[1][t][r];
           }
       }
   }
   ```

#### Step B-2 Micro-Architecture Tuning Ladder (A/B on `compute-b70` via `ce-bench --phase2`)

After Step B-1 passes all 5 gates and establishes a baseline, Codex should test these **3 targeted refinements** sequentially and keep every strict winner (while keeping `0 B` spill and `memcmp == 0`):

1. **Zero-Extra-GRF `k == 0` FPU+XMX Interleaved Fold:**
   - Keep `dot[2][4]` live across the loop boundary (initialize `prev_sw0/1, prev_c0/1` and read `stage_sa[nxt]` / `stage_rs[nxt]` BEFORE overwriting `nxt`!).
   - At `k == 0` of group `g > 0`: for each `j ∈ {0, 1}` and `t ∈ {0..3}`, fold the 8 lanes of `dot[j][t]` into `acc[j][t]` **immediately before** resetting `dot[j][t] = intel_sub_group_i8_i4_matrix_mad_k32(frag[t], b, (int8)0)`. Emit one final fold after the loop for `g = groups - 1`.
   - **Why it wins:** Overlaps 64 `cvti2f` + 128 FP32 FMAs directly with 8 XMX DPASes (dual-issue FPU + XMX on Xe2 XVE) using **0 extra GRFs** (`~208 GRFs` total).
2. **Hardware L2 Prefetch for `weights` (`g + 2`):**
   - Probe `cl_intel_subgroup_2d_block_io` on `compute-b70`'s `ocloc` (`#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable`) — or standard OpenCL `prefetch((global const char *)&weights[(b0_base + g2 * 8u) * 16u], 2048)` — to pull group `min(g + 2u, groups - 1u)` (`2 KiB` per 16-col stripe) into L2 while `g` computes. Measure `M = 128` and `M = 512` delta (`M = 128` benefits most from hiding DRAM weight miss latency).
3. **B-in-SLM / Tile-Shape Micro-Ablation (`B` in L1 vs `B` in SLM vs `128 × 128`):**
   - Compare:
     - **B1a (Primary):** `64 × 256`, `A` double-buffered in SLM (`33.8 KiB`), `B` in L1 + reg-pipelined (`1` barrier/group).
     - **B1b:** `64 × 256`, single-buffered `A` (`16 KiB`) + single-buffered `B` (`32 KiB`) in SLM (`48.5 KiB`, `2` barriers/group — halves worst-case L2 `B` traffic if the 2 M-SGs drift out of L1 lockstep).
     - **B2:** `128 × 128` (`4 × 4` SGs), single-buffered `A` (`32 KiB`) + `B` (`16 KiB`) in SLM (`48.5 KiB`, `4×` A reuse + `4×` B reuse).
   - Lock in whichever variant achieves the highest geometric-mean Raw TOPS across `M ∈ {128, 512, 2048}` × `N ∈ {8704, 19968}` with `0 B` spill and `slm_bytes <= 65536`.

---

### 3.3 Kernel 2: `qat_quant_g256_prefill` (Inside `src/kernels/opencl/qat_gemm.cl`)

Eliminates the 8× scattered store amplification of `qat_quant_g256` without altering `RotatedAct.data` layout or touching `qat_gemv.cl`:

- **Workgroup size:** `reqd_work_group_size(128, 1, 1)` = **8 SIMD16 subgroups** (`sg = 0..7` handles the 8 rows of one `tile_m = row / 8` for one group `g`).
- **Grid:** `((M + 7) / 8) * groups` workgroups (**identical** thread count `((M + 7) & ~7u) * groups * 16` as `qat_quant_g256`!).
- **SLM:** `local short s_q[8][8][16];` = **`2,048 B`** (0 bank conflicts on both write and read!).
- **Algorithm (100% bit-identical to `qat_quant_g256`):**
  1. `uint wg = get_group_id(0);`, `uint tile_m = wg / groups;`, `uint g = wg % groups;`
  2. `uint sg = get_local_id(0) >> 4;`, `uint lane = get_sub_group_local_id();`
  3. `uint row = tile_m * 8u + sg;`, `uint idx = row * groups + g;`
  4. Run the **exact same** `vload2`, `peak = sub_group_reduce_max`, `sum = sub_group_reduce_add`, `rs[idx]` / `act_scale[idx]` writes (for `!lane && row < M`), and `convert_char2_sat_rte((v[i] * norm * 127.0f) / denom)` as `qat_quant_g256`.
  5. Store into SLM: for `i = 0..7`: `s_q[i][sg][lane] = as_short(q);` (16 consecutive shorts per SG = 0 bank conflicts).
  6. `barrier(CLK_LOCAL_MEM_FENCE);`
  7. Transpose in registers and emit **1 coalesced 256-byte `short8` store per SG**:
     ```opencl
     short8 out = (short8)(s_q[sg][0][lane], s_q[sg][1][lane], s_q[sg][2][lane], s_q[sg][3][lane],
                           s_q[sg][4][lane], s_q[sg][5][lane], s_q[sg][6][lane], s_q[sg][7][lane]);
     a_v[((tile_m * groups + g) * 8u + sg) * 16u + lane] = out;
     ```
- **CMake flag:** Update `CMakeLists.txt` so `qat_gemm` builds with `EXTRA_OPTIONS "-cl-fp32-correctly-rounded-divide-sqrt"` (mandatory for `qat_quant_g256_prefill`'s `peak / 127.0f` and `/ denom` to match `qat_quant_g256` & `check_a()` bit-for-bit; zero-cost no-op for `qat_gemm` which has no FP32 divides).

---

### 3.4 Host Dispatch & Edge-Shape Matrix (`src/quant/qat_backend.{hpp,cpp}`, `apps/bench/bench_phase2.cpp`)

1. **In `src/quant/qat_backend.hpp`:**
   ```cpp
   static constexpr uint32_t linear_group_size = 32;
   static constexpr uint32_t gemm_tile_m = 64;
   static constexpr uint32_t gemm_tile_n = 256;
   static constexpr uint32_t gemm_wg_size = 256;
   ```
2. **In `src/quant/qat_backend.cpp`:**
   - In `Impl`:
     - `Kernel matrix{api, prefill.get(), "qat_gemm", gemm_wg_size};`
     - `Kernel quant_prefill{api, prefill.get(), "qat_quant_g256_prefill", 128};`
   - In `prepare_input(...)`:
     - Dispatch `impl->quant` for `m <= 32` (zero decode change) and `impl->quant_prefill` for `m > 32`, both with `((m + 7) & ~7u) * groups * 16` threads.
   - In `gemm(...)`:
     - Threshold remains **`a.M <= 32` → `impl->linear[(a.M - 1) / 8]`** (100% untouched!) and **`a.M >= 33` → `impl->matrix`**.
     - Grid for `a.M > 32`:
       ```cpp
       uint32_t groups_m = (a.M + gemm_tile_m - 1) / gemm_tile_m;
       uint32_t groups_n = (w.out_features + gemm_tile_n - 1) / gemm_tile_n;
       uint32_t threads = groups_m * groups_n * gemm_wg_size;
       ```
3. **In `apps/bench/bench_phase2.cpp`:**
   - Replace hardcoded `128u`, `(m / 128) * (n / 64)`, and `qat_quant_g256` for `m > 32` with `QatLinearBackend::gemm_tile_m`, `gemm_tile_n`, `gemm_wg_size`, ceiling grid `((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n)`, and `m <= 32 ? "qat_quant_g256" : "qat_quant_g256_prefill"` (on `m <= 32 ? mv.get() : mm.get()`).
4. **Muse Glimmer 1.5 + Test Edge-Shape Coverage Matrix:**

| Shape | `M` | `N` | `K` (`groups`) | `tile_m × tile_n` WGs | Tail Clamping Active? |
|---|---:|---:|---:|---:|---|
| `qkvg4` (prefill) | `1024` | `8,704` | `6,656` (`26`) | `16 × 34 = 544` | None (`N % 256 == 0, M % 64 == 0`) |
| `o_proj` (prefill) | `1024` | `6,656` | `4,096` (`16`) | `16 × 26 = 416` | None (`N % 256 == 0, M % 64 == 0`) |
| `mlp_gu4` (prefill) | `1024` | `39,936` | `6,656` (`26`) | `16 × 156 = 2,496` | None (`N % 256 == 0, M % 64 == 0`) |
| `down_proj` (prefill) | `1024` | `6,656` | `19,968` (`78`) | `16 × 26 = 416` | None (`N % 256 == 0, M % 64 == 0`) |
| `lm_head` (full-logits) | `33..1024` | `202,048` | `6,656` (`26`) | `ceil(M/64) × 790` | **Yes** (`N % 256 == 64`; `n0/n1` clamped, `col < N` guarded) |
| `test_qat_b70` edges | `33, 63, 64, 65, 128, 512, 1025` | `48, 144, 272` | `256, 768, 6656` | `1..17 × 1..2` | **Yes** (both `M % 64 != 0` and `N % 256 != 0`) |

---

## 4. 5-Gate Kernel Contract & Zero-Cost Verification Plan

Every change to `qat_gemm.cl` (both `qat_gemm` and `qat_quant_g256_prefill`) must pass all 5 gates in `tests/contract/test_qat_b70.cpp` + `scripts/audit-phase2.sh`:

1. **Gate 1 (Non-Finite Class Parity vs FP64 Oracle `ref_cpu::qat_matmul`):**
   - `edge_contract` injects `NaN` (`0x7fc0`/`0x7e00`), `+Inf` (`0x7f80`/`0x7c00`), `-Inf` (`0xff80`/`0xfc00`) in both activations `x` and `weight_offset` at `k = 768`, checking `same_class()` on `rs`, `act_scale`, and `y` across `M = 1..32, 33, 63, 64, 65, 128, 512`.
   - **Planted control (must fail red):** `drop NaN` (`close_to(0, NAN)`).
2. **Gate 2 (Repeatability & Non-Aliasing Guard Bytes):**
   - 5 back-to-back runs in `evaluate(..., 5)` with `0xa5` 64-byte leading/trailing guards and `0x11 + run` output poison on `x`, `codes`, `scales`, `sums`, and `y`. Bit-identical across all 5 runs; inputs unmodified.
   - **Planted control (must fail red):** `clobber guard` (`w.data[-1] = 0`).
3. **Gate 3 (Edge Shapes, Bit-Exact Row-Invariance & DPAS Reference):**
   - Extend `edge_contract` in `test_qat_b70.cpp` to also test `N = 272` (crosses `BN = 256` tile boundary with a 16-col tail!) and `M ∈ {1025, 512, 257, 128, 65, 64, 63, 33, 32..1}`.
   - Assert **bit-for-bit equality (`memcmp == 0`)** across all `M` values (proving `qat_gemm` + `qat_quant_g256_prefill` produce identical bits to `qat_linear_s8s4_*` + `qat_quant_g256`!) AND tolerance match against `ref_cpu::qat_matmul(..., QatMode::A8Bf16)`.
   - Verify `test_xe2_dpas` and `test_5gates_b70` remain green.
   - **Planted control (must fail red):** `missing group correction` (`close_to(0, 1)`).
4. **Gate 4 (FP32 Accumulation Proof — `~2^20` Cancellation Stress):**
   - `accumulation_contract` runs `gate4_accumulation` through the prefill path (`K = 16384`, `q = 0x88` so `dot = 0` and output tests pure FP32 group-sum cancellation across 64 groups) + add a `M = 65` cancellation case so `qat_gemm` (`M > 32`) is directly exercised by Gate 4!
   - **Planted control (must fail red):** `bf16 accumulator` (must fail `gate4_accumulation`).
5. **Gate 5 (BMG-G31 Hardware Limits & Zero-Cost Production Isolation):**
   - `ocloc_embed.cmake` build-time hard fail if `grf_count != 256`, `spill_size > 0`, or `slm_size > 131072`.
   - `test_qat_b70` asserts `bin.grf_mode == 256`, `bin.spill_bytes == 0`, `bin.slm_bytes <= 65536` (with planted `spill_bytes = 64` control failing red).
   - **`scripts/audit-phase2.sh`:** Extracts raw `.zebin` bytes from `build/release/*.hpp` and `build/diagnostic/*.hpp`, verifies SHA-256 and `cmp` byte-equality across **all** modules (`qat_gemm` identical between `release` and `diagnostic`; `qat_gemv` & `repack_qat` hashes unchanged vs baseline!).
   - **Local Host Verification (`CE_HAS_OCLOC=OFF`):** Build both `release` and `diagnostic` locally (without `ocloc`) and confirm **10/10 host CTests pass** with zero warnings (`-Wall -Wextra -Wpedantic`).

---

## 5. Exact Sequential B70 A/B Benchmark & Acceptance Gate

### 5.1 Pre-Flight GPU Hygiene (Mandatory Before Every Timing Run)

```bash
scripts/remote-b70.sh check-gpu
# Confirm: xe-serve not running, port 8000 closed, idle power ~15-30 W, Sysman free >= 24 GiB.
```

### 5.2 Build, Audit & Contract Suite (Both Presets)

```bash
for preset in release diagnostic; do
    scripts/remote-b70.sh build "$preset"
    scripts/remote-b70.sh test "$preset"
done
# On compute-b70 inside ~/work/custom-engine:
scripts/audit-phase2.sh
```

### 5.3 Sequential A/B Micro- & End-to-End Benchmarks

Run sequentially with zero concurrent GPU workloads, recording GPU MHz, board W, package/VRAM °C, pooled & median rates, and `token_sha256`:

```bash
# 1. Phase-2 QAT linear sweep (M = 1, 8, 16, 24, 32, 128, 512, 2048; N = 19968, 8704; K = 6656)
#    Verifies backend_bit_exact=true on every shape and checks 0 regression on M=1..32!
for preset in release diagnostic; do
    scripts/remote-b70.sh run "$preset" ce-bench --phase2 --json "docs/benchmarks/opt1-phase2-${preset}.json"
done

# 2. End-to-end Muse Glimmer 1.5 30B QAT 4K & 16K prefill (coding chat, equal-length warmup, BF16 KV)
M=~/llm/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4
P='Write a concise C++20 function to check if a number is prime.'
for n in 4096 16384; do
    scripts/remote-b70.sh run release ce-verify --generate "$M" \
        --warmup --kv bf16 --prefill-tokens "$n" --max-tokens 1 --prompt "$P"
done

# 3. Decode & speculative regression check (serial + W23 DBlaze-P8 parity)
D=~/llm/models/muse-glimmer/DBlaze-P8
scripts/remote-b70.sh run release ce-verify --check-chunk-parity "$M"
scripts/remote-b70.sh run release ce-verify --check-spec-parity "$M" --drafter "$D" --max-tokens 64
scripts/remote-b70.sh run release ce-verify --generate "$M" --warmup --kv bf16 --max-tokens 64 --prompt "$P"
```

### 5.4 Quantitative Acceptance Gate (All Must Pass to Merge)

| Check | Baseline | Acceptance Gate |
|---|---|---|
| `qat_gemm` Raw (`M=512 & 2048, N=19968, K=6656`) | `152.5` / `148.3 TOPS` | **`≥ 220 TOPS`** (stretch `≥ 250 TOPS`; trigger Path A `ngen` if `< 220 TOPS` after B-1 + B-2) |
| `qat_gemm` Raw (`M=128, N=19968, K=6656`) | `74.4 TOPS` | **`≥ 140 TOPS`** (`≥ 1.88×` lift) |
| `qat_gemm` Full / Raw ratio (`M=512, N=8704`) | `89.6%` (`0.050 ms` quant) | **`≥ 94%`** (`qat_quant_g256_prefill` eliminates scattered-store bottleneck) |
| 4K QAT Prefill (`ce-verify`, BF16 KV) | `1,777.8 tok/s` | **`≥ 2,200–2,500 tok/s`** |
| 16K QAT Prefill (`ce-verify`, BF16 KV) | `1,379.1 tok/s` | **`≥ 1,650 tok/s`** |
| Prefill Next-Token `token_sha256` (4K / 16K) | `f0add6bf19ea...` / `f8f10442a6ad...` | **Bit-identical match** (0 ULP drift!) |
| `M = 1..32` QAT Decode (`ce-bench --phase2` & `ce-verify`) | `549.6 GB/s` (`M=1`), `34.48 tok/s` | **`0%` regression** (within `±1%` measurement noise; `qat_gemv` `.zebin` SHA-256 unchanged) |
| 5-Gate Contract (`test_qat_b70`, all CTests) | `15/15` B70, `10/10` local | **`100%` pass** (release & diagnostic, both local and B70) |
| Hardware & Zero-Cost Isolation (`audit-phase2.sh`) | `256` GRF, `0 B` spill, `16 KiB` SLM | **`256` GRF, `0 B` spill, `≤ 64 KiB` SLM**, `release == diagnostic` byte-for-byte `.zebin` SHA-256 |
