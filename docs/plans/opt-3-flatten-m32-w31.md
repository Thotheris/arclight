# Opt-3: Flattening the `M = 24 → 25` Verify Cliff to Unlock `W = 31` Wide Trees

> **Track:** Opt-3 (Arclight Optimization Frontier)  
> **Target Silicon:** ASRock Intel Arc Pro B70 Creator 32GB (`8086:e223`, Battlemage `BMG-G31` / Xe2-HPG) on `compute-b70`  
> **Target Model:** Meta **Muse Glimmer 1.5 30B** (`FRAC_Q4_256` Meta INT4 QAT) + **`DBlaze-P8`** Wide-Tree Speculative Decoding  
> **Primary Goal:** Collapse the `M = 24 → 25` QAT linear latency cliff (`+7.6%` on `N=19,968`, `+19.0%` on `N=8,704`) to **`< 3%`**, unlocking **`W = 31` (`M = 32`)** wide-tree verification for **`+5–10%` net speculative decode throughput** with **`0 B` register spill** and **100% bit-exact serial `token_sha256` parity**.

---

## 1. Exact Root-Cause Analysis of the `M = 24 → 25` Cliff

### 1.1 Ground-Truth Measurements & Clearing Up Misconceptions

Before redesigning `qat_gemv.cl`, establish what the current production code in [qat_gemv.cl](../../src/kernels/opencl/qat_gemv.cl) and [qat_backend.cpp](../../src/quant/qat_backend.cpp) **actually** executes:

- `QatLinearBackend::gemm()` dispatches `a.M <= 32` to `impl->linear[(a.M - 1) / 8]`, i.e. `qat_linear_s8s4_{1,2,3,4}` with `linear_group_size = 32` (2 SIMD16 subgroups/WG, 1 subgroup per 16 output columns, `N / 16` total subgroups).
- `qat_linear_s8s4_4` (`M = 25..32`) does **NOT** split into two passes (`24 + 8`), does **NOT** reload weights twice from GDDR6, and does **NOT** spill registers (`grf_mode = 256`, `spill_bytes = 0`, `slm_bytes = 0` in [p2-linear-kernels.json](../benchmarks/p2-linear-kernels.json)).
- Yet empirical B70 sweeps still show a sharp **discontinuous cliff** when switching from `qat_linear_s8s4_3` (`M = 24`) to `qat_linear_s8s4_4` (`M = 25..32`):

| Benchmark & Shape (`K = 6,656`) | `M = 1` | `M = 8` | `M = 16` | `M = 24` | `M = 25` / `M = 32` | `M = 24 → 25/32` Delta |
|---|---:|---:|---:|---:|---:|---:|
| `test_qat_b70` sweep, `N = 19,968` (raw) | — | — | — | `0.1395 ms` | `0.1501 ms` (`M=25`) | **`+7.6%`** |
| `test_qat_b70` sweep, `N = 8,704` (raw) | — | — | — | `0.0448 ms` | `0.0534 ms` (`M=25`) | **`+19.0%`** |
| `p2-linear-kernels.md`, `N = 19,968` (raw) | `0.1247 ms` (`178.9 W`) | `0.1268 ms` (`185.5 W`) | `0.1347 ms` (`203.1 W`) | `0.1409 ms` (`216.6 W`) | `0.1534 ms` (`223.7 W`) | **`+8.86%`** (`+12.5 µs`) |
| `p2-linear-kernels.md`, `N = 8,704` (raw) | `0.0317 ms` (`170.4 W`) | `0.0343 ms` (`182.5 W`) | `0.0386 ms` (`205.4 W`) | `0.0415 ms` (`226.8 W`) | `0.0461 ms` (`244.4 W`) | **`+11.03%`** (`+4.6 µs`) |

Notice the smoking-gun power & slope signature on `N = 19,968` (`2,800 MHz` pinned, well below the `275 W` power cap, achieving only `55.5 TOPS` = `15.3%` of BMG-G31's `361.6 TOPS` XMX ceiling):
- `T = 2 → 3` (`M = 16 → 24`): latency `+6.24 µs`, board power **`+13.5 W`**.
- `T = 3 → 4` (`M = 24 → 32`): latency **`+12.48 µs` (2.0× steeper!)**, board power **`+7.2 W` (half the slope!)**.

When dynamic power growth drops in half at the exact tile boundary where latency slope doubles, the kernel hit a **latency-hiding / instruction-scheduling / memory-stall cliff** — NOT a compute or thermal ceiling.

---

### 1.2 BMG-G31 (Xe2-HPG) Hardware Accounting

All GRF calculations below use BMG-G31's exact Xe2-HPG parameters:
- **Compute:** `32` Xe2-Cores × `8` XVEs = **`256` XVEs**, `256` XMX engines, native **`SIMD16`**.
- **GRF file:** Each GRF is **512 bits = `64 B`** (`16 lanes × 32-bit` = **1 GRF per SIMD16 `float`/`int`**).
  - **`128-GRF` mode:** `8,192 B/thread` (`128 × 64 B`), **`8` HW threads/XVE** (`64` threads/Xe2-Core = **`2,048` resident subgroups GPU-wide**).
  - **`256-GRF` mode:** `16,384 B/thread` (`256 × 64 B`), **`4` HW threads/XVE** (`32` threads/Xe2-Core = **`1,024` resident subgroups GPU-wide**).
- **L1$ / SLM:** `256 KiB` unified per Xe2-Core (up to `128 KiB` SLM), `128 B/cycle` LSC bandwidth. **L2:** `24 MiB`. **GDDR6:** `605.0 GB/s` peak streaming (`540.9 GB/s` sustained practical).
- **Native DPAS operand sizes (per SIMD16 thread):**
  - `short8` (`A` fragment, `8 × 32` `s8`): `16 lanes × 16 B = 256 B` = **`4 GRFs`**.
  - `int4` (`B` fragment, `32 × 16` `s4`): `16 lanes × 16 B = 256 B` = **`4 GRFs`**.
  - `int8` (`dot`, `8 × 16` `s32`) and `float8` (`acc`, `8 × 16` `fp32`): `16 lanes × 32 B = 512 B` = **`8 GRFs`**.

---

### 1.3 Four Compounding Root Causes in `src/kernels/opencl/qat_gemv.cl`

Line-by-line inspection of `linear(ARGS, tiles)` ([qat_gemv.cl:48-84](../../src/kernels/opencl/qat_gemv.cl#L48-L84)) reveals **four** interacting bottlenecks:

#### Root Cause 1 — `#pragma unroll 8` Blows Past the 256-GRF Ceiling at `tiles = 4`, Triggering IGC Register-Pressure Scheduler Serialization
```c
float8 acc[4] = {0};                                   // 8 * T GRFs
for (uint g = 0; g < groups; ++g) {
    float sw = ..., c = ...;                           // 2 GRFs held live across i=0..7!
    float sa[2], sum[2];                               // 4 GRFs held live across i=0..7!
    int8 dot[4] = {0};                                 // 8 * T GRFs
    #pragma unroll 8
    for (uint i = 0; i < 8; ++i) {
        int4 b = weights[((base + g) * 8 + i) * 16 + lane];       // 4 GRFs * U
        for (uint t = 0; t < tiles; ++t) {
            short8 frag = a[((t * groups + g) * 8 + i) * 16 + lane]; // 4 * T GRFs * U
            dot[t] = intel_sub_group_i8_i4_matrix_mad_k32(frag, b, dot[t]);
        }
    }
    ...
}
```
Exact GRF demand if IGC hoists all 8 unrolled `i` steps to hide GDDR6/L2 latency:

| Live Register Class | `T = 1` (`M≤8`) | `T = 2` (`M≤16`) | `T = 3` (`M≤24`) | `T = 4` (`M≤32`) |
|---|---:|---:|---:|---:|
| `acc[T]` (`float8`) + `dot[T]` (`int8`) | 16 GRFs | 32 GRFs | 48 GRFs | **64 GRFs** |
| Prematurely live `sw, c, sa, sum` + args/ptrs | ~22 GRFs | ~22 GRFs | ~24 GRFs | **~24 GRFs** |
| Fully hoisted `#pragma unroll 8` loads (`4·(T+1)·8`) | 64 GRFs | 96 GRFs | 128 GRFs | **160 GRFs** |
| UGM address payloads & SWSB temps | ~20 GRFs | ~20 GRFs | ~20 GRFs | **~20 GRFs** |
| **Peak GRFs for full 8-deep lookahead** | **~122 GRFs** | **~170 GRFs** | **~220 GRFs (fits)** | **~268 GRFs (> 256!)** |

At `T = 3` (`M = 17..24`), `~220 GRFs` fits inside the `256-GRF` ceiling so IGC hoists 6–8 deep weight/activation loads in flight. At `T = 4` (`M = 25..32`), full hoisting hits `~268 > 256 GRFs`, forcing IGC's register-pressure-aware pre-RA scheduler to **serialize load-use chains** to avoid spilling (`0 B` spill) — cutting per-thread memory-level parallelism (MLP) right at `M = 24 → 25`.

#### Root Cause 2 — Zero Cross-Group `B` Prefetch & Premature Scattered Metadata Gathers
1. **Stall across every group epilogue:** During the 32-row FP32 dequant/correction epilogue (`32 × ~5 = ~160` SIMD16 vector ops per group `g`), **zero** GDDR6 `weights` loads for group `g + 1` are in flight. Every group boundary pays an exposed GDDR6/L2 round-trip latency stall.
2. **Scattered 16-way metadata gathers at loop top:** Lines 57–63 load `act_scale[min(h*16+lane, m-1)*groups + g]` and `rs[...]`. Because `act_scale` and `rs` are row-major `[M, groups]`, adjacent SIMD16 lanes stride by `groups × 4 B` (`104 B` for `K=6,656`, `312 B` for `K=19,968`), issuing **4 scattered 16-lane gather messages** (up to 64 cache-line touches per subgroup per group) *before* the first weight load and holding `sw, c, sa[0..1], sum[0..1]` live for 6 GRFs across the entire `i = 0..7` loop.

#### Root Cause 3 — Severe Under-Occupancy on Small-`N` Projections + 256-GRF Tail Wave on `N = 19,968`
Because `qat_backend.cpp` launches `N / 16` subgroups with **no M-split and no K-split**, real Muse Glimmer 1.5 30B projections severely underfill BMG-G31's `256` XVEs (`1,024` slots in 256-GRF / `2,048` slots in 128-GRF):

| Muse Glimmer 1.5 Projection | `N` | `K` | Weight MB | Subgroups (`N/16`) | Threads/XVE | 256-GRF Waves (`1,024`) | 128-GRF Waves (`2,048`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`qkvg` (stacked)** | **8,704** | 6,656 | 29.87 MB | **544** | **2.125** | 0.53 wave (**47% empty!**) | 0.27 wave |
| **`o_proj`** | **6,656** | 4,096 | 14.07 MB | **416** | **1.625** | 0.41 wave (**59% empty!**) | 0.20 wave |
| **`down_proj`** | **6,656** | **19,968** | **68.53 MB** | **416** | **1.625** | 0.41 wave (**59% empty!**) | 0.20 wave |
| `gate_proj` (`ce-bench`) | 19,968 | 6,656 | 68.53 MB | 1,248 | 4.875 | **`1 + 0.22` (22% tail wave!)** | **1.00 wave (no tail!)** |
| **`mlp_gu` (stacked)** | **39,936** | 6,656 | 137.07 MB | 2,496 | 9.750 | `2 + 0.44` waves | `1 + 0.22` waves |
| **`lm_head`** | **202,048** | 6,656 | 693.40 MB | 12,628 | 49.33 | 12.33 waves | 6.17 waves |

This directly explains why the `M = 24 → 25` cliff is **2.5× worse on `N = 8,704` (`+19.0%`) than `N = 19,968` (`+7.6%`)**:
- On `N = 19,968`, 4 threads/XVE partially mask per-thread IGC load-scheduling stalls (though wave 2 still leaves 78% of the GPU idle).
- On `N = 8,704` (`2.125` threads/XVE) — and even worse on **`down_proj` (`N = 6,656, K = 19,968`, 27% of all 52L weights at only `1.625` threads/XVE!)** — there are **no spare resident threads per XVE** to hide serialized load/ALU stalls.

#### Root Cause 4 — `4:1` Activation-to-Weight L1/L2 Traffic Ratio & L1$ Thrashing at `M = 32`
At `T = 4`, each subgroup computes `32 × 16` (`4×` reuse of `B`, only **`1×` reuse of `A`**):
- Per K32 step, each subgroup reads `256 B` of `B` and **`1,024 B` of `A`** (`32` UGM `A` loads vs `8` `B` loads per group `g`).
- Across `N = 19,968`, `A` read traffic reaches **`265.8 MB`** (`4×` the weight matrix!), and `A`'s footprint is **`208 KiB`** at `K = 6,656` and **`624 KiB`** (> BMG-G31's `256 KiB` L1$!) on `down_proj` (`K = 19,968`).
- Meanwhile, 32 concurrent subgroups/Xe2-Core stream non-reused `weights` through L1$, evicting `A` into L2.

---

### 1.4 Full Pipeline Hidden-Cliff Audit at `M = 32` (`W = 31` + 1 Anchor)

Every non-linear stage in a 52-layer verify step was inspected line by line at `M = 32`:

| Stage / File | Grid & Geometry at `M = 24` vs `M = 32` | `M = 32` Edge Safety (`bit 31`, Buffers) | Hidden Cliff? |
|---|---|---|---|
| `qat_quant_g256` ([qat_gemv.cl:8](../../src/kernels/opencl/qat_gemv.cl#L8)) | `624` vs `832` SGs (`+0.31 µs` measured in `p2-linear-kernels.md`: `6.03 → 6.34 µs`) | `((m + 7) & ~7u) = 32` exact | **None** (`0.3 µs`) |
| `expand_step` ([glimmer_attn.cl:25](../../src/kernels/opencl/glimmer_attn.cl#L25)) | `2` WGs × `16` = `32` threads | `mask |= 1u << j`, `j ∈ 0..31` (valid unsigned shift); `StepState` arrays = `[32]` | **None** |
| `qk_norm_rope_kv_store` ([glimmer_attn.cl:202](../../src/kernels/opencl/glimmer_attn.cl#L202)) | `{36, 24}` vs `{36, 32}` SGs (`864 → 1,152` SGs) | `RING = 2080 = 2048 + 32`: 32 uncommitted tree slots 100% disjoint from 2,048 committed SWA slots | **None** (linear) |
| `gqa_attn_decode_splitkv` ([glimmer_attn.cl:255](../../src/kernels/opencl/glimmer_attn.cl#L255)) | `{m*8, splits}` (`192` vs `256` head-tiles × `16..128` splits) | `anc_mask[r] & (1u << j)` valid for `j = 0..31`; `decode_scratch_bytes` sized for `kMaxTreeRows = 32` (`69.2 MB`) | **None** (`~+0.5–0.8 ms` / 52L) |
| `gqa_attn_split_merge` ([glimmer_attn.cl:286](../../src/kernels/opencl/glimmer_attn.cl#L286)) | `768` vs `1,024` SGs | `1,024` = **exact 1.00 full wave** in 256-GRF mode | **None** (cleaner fit!) |
| `kv_compact` ([glimmer_attn.cl:373](../../src/kernels/opencl/glimmer_attn.cl#L373)) | 1 SG copies `keep ≤ 32` accepted rows | Forward walk `pos + path[r] → pos + r`, safe across `RING = 2080` wrap | **None** (`< 0.1 ms`) |
| `glimmer_seams.cl` (`embed`, `rmsnorm`, `post_norm_res_pre_norm`) | `{24}` vs **`{32}` WGs** (`256` threads/WG) | **32 WGs = exact 1 WG per Xe2-Core across all 32 Xe2-Cores** (`M = 24` left 25% of cores idle!) | **None (better fit at `M=32`!)** |
| `attn_gate_apply`, `swiglu_bf16` ([glimmer_seams.cl:199](../../src/kernels/opencl/glimmer_seams.cl#L199)) | `{2, m}` (`48 → 64` WGs), `{39, m}` (`936 → 1,248` WGs) | Batched 2D grid, exact | **None** (`< 0.4 ms` / 52L) |
| `lm_head` linear (`N = 202,048`) | Runs through `qat_linear_s8s4_*` (`693.4 MB`) | Flattened automatically by Opt-3 `qat_gemv.cl` | **Fixed by Opt-3** |
| `logit_softcap_topk64` + `merge` ([lm_head.cl:39](../../src/kernels/opencl/lm_head.cl#L39)) | `m * 198` WGs (`4,752 → 6,336` WGs, `128 GRF`, `128 B` SLM, `0 B` spill) | `scratch.cpp` pre-allocates `batch = 32` (`25.87 MB` logits, `3.24 MB` partial, `16 KiB` top) | **None** (`~+0.2–0.35 ms`; keep `cap()` before `key()` for exact tie-break parity!) |

**Conclusion:** `qat_gemv.cl` is the **sole** cliff at `M = 24 → 25..32`. Every other stage is either linear (`< 1.2 ms` total across all 52 layers + head) or fills BMG-G31's 32 Xe2-Cores *more* cleanly at `M = 32` than `M = 24`.

---

## 2. Kernel Redesign for Flat `M = 1..32` QAT Decode/Verify (`0 B` Spill)

### 2.1 Non-Negotiable Correctness & ABI Invariants

1. **Bitwise Cross-`M` Parity (`memcmp == 0`):** [test_qat_b70.cpp:243](../../tests/contract/test_qat_b70.cpp#L243) asserts that **every `M ∈ {1..32}` produces bit-identical FP32 output to `qat_gemm` (`M = 512`)**. Therefore:
   - **Do NOT use Split-K across `g` with FP32 partial-sum reduction.** FP32 addition is non-associative; splitting `g = 0..groups-1` across subgroups breaks `memcmp(y_M, y_512) == 0` and `--check-chunk-parity`.
   - Every kernel MUST accumulate `g = 0, 1, ..., groups - 1` in **strict ascending order** using the exact expression from `qat_gemm.cl`:
     ```c
     acc[t][r] += (float)dot[t][r] * (scale * sw) + rowsum * c;
     ```
2. **100% `RotatedAct` ABI Compatibility (Composes with Opt-1 & Opt-2):**
   - Preserve exact layouts of `a` (`[ceil(M/8), groups, 8, 16, short8]`), `act_scale` (`[M, groups]` FP32), `rs` (`[M, groups]` BF16), `weights` (`[N/16, groups, 8, 16, int4]`), `scales` (`[N/16, groups, 16]` FP16), and `corr` (`[N/16, groups, 16]` BF16).
   - This keeps `glimmer_seams.cl`'s producer-prequant kernels (`post_norm_res_pre_norm_qat`, `attn_gate_qat_prequant`, `swiglu_qat_prequant`), `qat_gemm.cl`, and `dflash2.cl` 100% compatible without ABI churn.
3. **Odd `N / 16` Safety:** `QatLinearBackend::supports()` only guarantees `N % 16 == 0` (synthetic tests use `N = 16, 48, 144`; all Muse Glimmer 1.5 projections satisfy `N % 128 == 0`). Any kernel spanning `2 × 16 = 32` columns per workgroup MUST clamp the tile index (`min(wg_col_tile, n / 16 - 1)`) for loads and guard stores with `if (col < n)`, keeping every subgroup convergent at `barrier()`.

---

### 2.2 Three-Variant Kernel Family & Exact Xe2 GRF Proofs

Instead of guessing a single micro-architecture without hardware counters, implement **three clean, zero-spill candidates** in `qat_gemv.cl` (plus a `128-GRF` build target `qat_gemv_128` via `ce_add_ocloc_kernel`, matching the proven `exl3_gemv` / `exl3_fixed` dual-GRF pattern in [CMakeLists.txt:153](../../CMakeLists.txt#L153)), benchmark all three sequentially on `compute-b70` across every Muse Glimmer 1.5 shape, promote the empirical winner per `(M, N)` regime, and **remove unused dead variants before final commit**.

#### Candidate A (Primary — Cooperative `2×M × 2×N` SLM-Shared `A+B`, `128-GRF`)

**Core Idea:** Split the `32` rows across **2 M-halves** (`sg_m ∈ {0, 1}`, each computing only `T = 2` = `16` rows!) and share **2 N-tiles** (`sg_n ∈ {0, 1}`, `32` columns) inside one `WG = 64` (`4` SIMD16 subgroups) workgroup!
- **GDDR6 `B` traffic:** **`1.0×`** — each of the two 16-column `B` tiles (`2 KiB`) is loaded ONCE cooperatively by `sg_m = 0` (`i = 0..3`) and `sg_m = 1` (`i = 4..7`) into SLM and reused by BOTH M-halves (`4×` total B reuse across 32 rows, zero GDDR6 rereads!).
- **L1/L2 `A` traffic:** **Cut by `2×`** — the 4 subgroups each load only `1/4` of `A` (`2 KiB` = `8` `short8` vectors) into SLM, reused by both `sg_n = 0` and `sg_n = 1` (and immune to weight L1$ eviction, especially critical for `down_proj` `K = 19,968`!).
- **Scattered `act_scale`/`rs` gathers:** **Cut by `4×`** — only `sg_n == 0` loads `act_scale` and `rs` once into `local float s_sa[32], s_sum[32]`, read bank-conflict-free by all 4 subgroups!
- **Thread occupancy on small `N`:** **DOUBLES (`2×`)** — `N = 6,656` jumps from `416 → 832` SGs (`3.25` threads/XVE); `N = 8,704` jumps from `544 → 1,088` SGs (`4.25` threads/XVE)!
- **Epilogue latency:** **Cut by `2×`** per subgroup (`16` rows/SG in parallel across `sg_m = 0, 1` instead of `32` rows serially).

##### Exact GRF & SLM Proof for Candidate A (`qat_linear_s8s4_coop2x2_m32`, `128-GRF`)

| Resource | Exact Allocation per SIMD16 Subgroup | Count / Bytes |
|---|---|---:|
| `float8 acc[2]` (16 rows × 16 cols FP32) | Persistent across `g = 0..groups-1` | **16 GRFs** |
| `int8 dot[2]` (16 rows × 16 cols INT32) | Live during `i = 0..7` + epilogue | **16 GRFs** |
| `int4 b` (from SLM) + `short8 frag[2]` (from SLM) | Inner `i = 0..7` loop (`#pragma unroll 2`) | **12 GRFs** |
| `sw`, `c`, `sa`, `sum`, epilogue temps | Late-loaded after `i = 7` (overlaps `b`/`frag`) | *(6 GRFs, overlapped)* |
| Global/SLM base ptrs, `g`, `col_tile`, `sg_m`, `sg_n`, lane addrs | Loop & address state | **~24 GRFs** |
| **Peak Live GRFs** | `16 + 16 + 12 + 24` | **`~68 GRFs ≤ 128 GRFs` (`~60 GRF` margin → guaranteed `0 B` spill!)** |
| **SLM per WG (`WG = 64`, single-buffered)** | `s_a[4][8][16]` (`8,192 B`) + `s_b[2][8][16]` (`4,096 B`) + `s_sa[32]` (`128 B`) + `s_sum[32]` (`128 B`) | **`12,544 B` (`12.25 KiB`)** |
| **SLM Occupancy per Xe2-Core (`128 KiB` SLM)** | `floor(128 / 12.25) = 10` WGs = **`40` SGs/Xe2-Core** | **`5.0` threads/XVE** (`> 4.25` on `N=8,704`, `> 3.25` on `N=6,656`, `> 4.0` of 256-GRF!) |

##### Codex-Ready OpenCL C Reference Kernel (Candidate A — `qat_gemv_128.cl` or `-DCOOP_128`)

```c
// WG = 64 (4 SIMD16 subgroups): sg_m = sg / 2 (rows 0..15 vs 16..31),
// sg_n = sg % 2 (cols +0..15 vs +16..31). Grid = {ceil(N / 32), 1, 1}.
// Supports M in [17..32] (T=3: sg_m=1 computes 1 tile; T=4: both compute 2 tiles).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qat_linear_s8s4_coop2x2_m32(
    global const short8 *a, global const int4 *weights,
    global const float *act_scale, global const ushort *rs,
    global const half *scales, global const ushort *corr,
    global float *y, uint m, uint n, uint groups) {

    local short8 s_a[4 * 8 * 16];   // 8,192 B: [tile_m 0..3][k32 0..7][lane 0..15]
    local int4   s_b[2 * 8 * 16];   // 4,096 B: [sg_n 0..1][k32 0..7][lane 0..15]
    local float  s_sa[32];          //   128 B
    local float  s_sum[32];         //   128 B

    const uint lane = get_sub_group_local_id();
    const uint sg   = get_local_id(0) >> 4;   // 0..3
    const uint sg_m = sg >> 1;                // 0 or 1 (row half)
    const uint sg_n = sg & 1u;                // 0 or 1 (col half)
    const uint n16  = n >> 4;
    const uint raw_col_tile = get_group_id(0) * 2u + sg_n;
    const uint col_tile = min(raw_col_tile, n16 - 1u);
    const uint col = raw_col_tile * 16u + lane;
    const uint base_b = col_tile * groups;
    const uint row_base = sg_m * 16u;
    const uint active_tiles = m > row_base + 8u ? 2u : (m > row_base ? 1u : 0u);
    const uint total_tiles = (m + 7u) >> 3;   // 3 or 4

    float8 acc0 = (float8)0;
    float8 acc1 = (float8)0;

    #pragma unroll 1
    for (uint g = 0; g < groups; ++g) {
        // 1. Cooperative B load: sg_m=0 loads i=0..3, sg_m=1 loads i=4..7 for its sg_n.
        const uint w_off = ((base_b + g) * 8u + sg_m * 4u) * 16u + lane;
        const uint sb_off = (sg_n * 8u + sg_m * 4u) * 16u + lane;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            s_b[sb_off + j * 16u] = weights[w_off + j * 16u];
        }

        // 2. Cooperative A load: subgroup sg loads A row-tile `sg` (all 8 K32 steps).
        if (sg < total_tiles) {
            const uint a_off = ((sg * groups + g) * 8u) * 16u + lane;
            const uint sa_slm = (sg * 8u) * 16u + lane;
            #pragma unroll 2
            for (uint i = 0; i < 8; ++i) {
                s_a[sa_slm + i * 16u] = a[a_off + i * 16u];
            }
        }

        // 3. Cooperative metadata load: sg 0 loads rows 0..15, sg 1 loads rows 16..31.
        if (sg < 2u) {
            const uint r = sg * 16u + lane;
            const uint idx = min(r, m - 1u) * groups + g;
            s_sa[r]  = act_scale[idx];
            s_sum[r] = bf(rs[idx]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // 4. Compute 16 rows x 16 cols from SLM (100% B-reuse across sg_m, 2x A-reuse across sg_n).
        int8 dot0 = (int8)0;
        int8 dot1 = (int8)0;
        const uint b_slm = sg_n * 128u + lane;
        const uint a0_slm = (sg_m * 2u) * 128u + lane;
        const uint a1_slm = (sg_m * 2u + 1u) * 128u + lane;
        #pragma unroll 2
        for (uint i = 0; i < 8; ++i) {
            const int4 b = s_b[b_slm + i * 16u];
            if (active_tiles >= 1u) {
                const short8 f0 = s_a[a0_slm + i * 16u];
                dot0 = intel_sub_group_i8_i4_matrix_mad_k32(f0, b, dot0);
            }
            if (active_tiles >= 2u) {
                const short8 f1 = s_a[a1_slm + i * 16u];
                dot1 = intel_sub_group_i8_i4_matrix_mad_k32(f1, b, dot1);
            }
        }

        // 5. Late metadata load + exact FP32 epilogue (strict ascending g order).
        const uint meta = (base_b + g) * 16u + lane;
        const float sw = convert_float(scales[meta]);
        const float c  = bf(corr[meta]);
        if (active_tiles >= 1u) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                const float scale  = s_sa[row_base + r];
                const float rowsum = s_sum[row_base + r];
                acc0[r] += (float)dot0[r] * (scale * sw) + rowsum * c;
            }
        }
        if (active_tiles >= 2u) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                const float scale  = s_sa[row_base + 8u + r];
                const float rowsum = s_sum[row_base + 8u + r];
                acc1[r] += (float)dot1[r] * (scale * sw) + rowsum * c;
            }
        }

        // Ensure all subgroups finish reading s_a/s_b before next group overwrites SLM.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (col < n) {
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            if (row_base + r < m)      y[(row_base + r) * n + col]      = acc0[r];
            if (row_base + 8u + r < m) y[(row_base + 8u + r) * n + col] = acc1[r];
        }
    }
}
```
> **Note on `active_tiles` specialization:** Compile two specialized instantiations (`COOP_M24` where `sg_m=1` has `active_tiles=1` and `COOP_M32` where both have `active_tiles=2`) via a helper `always_inline` function so there are **zero** runtime `if (active_tiles >= ...)` branches inside the inner loop!

---

#### Candidate B (Low-SLM Single-Barrier — Cooperative `2×M × 1×N` Double-Buffered SLM-`B` + `next_b` Prefetch, `128-GRF`)

**Core Idea:** If `A` already hits L1$ on `K = 6,656` (`WG = 32`, `2` subgroups on the **same** 16-column stripe), stage **ONLY `B`** in double-buffered SLM (`local int4 s_b[2][8][16]` = **`4,096 B` = `4 KiB`**) and **prefetch `g + 1`'s `B` (`int4 next_b[4]` = `16 GRFs`) into registers during group `g`'s DPAS + epilogue**!
- **Occupancy:** `4 KiB` SLM → **100% hardware occupancy (`8.0` threads/XVE = `64` SGs/Xe2-Core)**, leaves **`≥ 192 KiB` L1$** for `A`!
- **Barriers:** Only **1** `barrier(CLK_LOCAL_MEM_FENCE)` per group `g` (because `s_b[g & 1]` is double-buffered!).
- **GDDR6 latency hiding:** `next_b[0..3]` loads for `g + 1` overlap 100% with the 16 DPAS + 16-row FP32 epilogue of group `g`!
- **Exact GRF proof (`128-GRF`):** `acc[2]` (`16`) + `dot[2]` (`16`) + `next_b[4]` (`16`) + `b_cur` (`4`) + `frag[2]` (`8`) + ptrs/addr (`~20`) = **`~80 GRFs ≤ 128 GRFs`** (`~48 GRF` margin → **`0 B` spill**).
- **Subgroup count:** Identical `2×` boost on small `N` (`832` SGs on `N=6,656`, `1,088` SGs on `N=8,704`, `2,496` SGs on `N=19,968`).
- **Optional `2×M × 4×N` (`WG = 128`, `16.25 KiB` SLM, `7.0` threads/XVE) check:** For `N >= 19,968` (`mlp_gu`, `lm_head`, `gate_proj`), `4×N` cuts `A` traffic by `4×` (do NOT use `WG = 128` on `N = 8,704` where `8,704 / 128 = 68 = 2×32 + 4` creates a bad 4-WG tail!).

---

#### Candidate C (Zero-SLM Software-Pipelined `1×M × 1×N` — Direct Upgrade to `qat_linear_s8s4_{1..4}`)

**Core Idea:** Directly fix Root Causes 1 & 2 inside the existing zero-SLM, zero-barrier `linear(ARGS, tiles)` kernel:
1. Replace `#pragma unroll 8` with **explicit 1-step `B` software pipelining (`b_cur`, `b_next`) + `#pragma unroll 2`**, and issue `b_next` for `(g + 1, i = 0)` **before** the group `g` FP32 epilogue so GDDR6 latency overlaps the 32-row epilogue.
2. Move `sw, c, sa, sum` loads **after** the `i = 0..7` DPAS loop (eliminating 6 GRFs of live pressure across `i = 0..7` and removing scattered gathers from the head of the weight stream).
3. Test compiling `qat_linear_s8s4_{1..4}` at **`128-GRF`** (and keep `256-GRF` fallback if `T = 4` spills even 1 byte in `128-GRF`).

##### Exact GRF Proof for Candidate C (`T = 4`, `32 rows × 16 cols`)

| Live Register Class | Exact GRFs (64 B/GRF) | Live Window |
|---|---:|---|
| `float8 acc[4]` (`32 × 16` FP32) | **32 GRFs** | Persistent across `g` |
| `int8 dot[4]` (`32 × 16` INT32) | **32 GRFs** | Inside `g` |
| `int4 b_cur, b_next` (double-buffered weight B) | **8 GRFs** | Inside `i = 0..7` (`b_next` spans epilogue) |
| `short8 frag0, frag1` (loaded 2 tiles at a time, immediately consumed by DPAS) | **8 GRFs** | Inside `i = 0..7` |
| Late-loaded `sw, c, sa[2], sum[2]` + epilogue temps | *(10 GRFs, overlaps `b_cur`/`frag`)* | Epilogue only |
| Args, ptrs, loop vars, UGM addr payloads | **~24 GRFs** | Persistent / transient |
| **Peak Live GRFs** | `32 + 32 + 8 + 8 + 24` | **`~104 GRFs`** (`24 GRF` margin under `128 GRF`; **`152 GRF` margin under `256 GRF`**!) |

##### Codex-Ready Software-Pipelined Inner Loop (Candidate C)

```c
__attribute__((always_inline))
inline void linear_pipelined(ARGS, uint tiles) {
    const uint col = get_global_id(0), lane = get_sub_group_local_id();
    if (col >= n) return;
    const uint base = (col >> 4) * groups;
    float8 acc[4] = {0};

    // Prologue: prefetch first weight tile (g=0, i=0) before loop entry.
    int4 b_cur = weights[(base * 8u) * 16u + lane];

    #pragma unroll 1
    for (uint g = 0; g < groups; ++g) {
        int8 dot[4] = {0};
        const uint w_g = (base + g) * 8u;

        #pragma unroll 2
        for (uint i = 0; i < 8; ++i) {
            // Issue next K32 weight load (including g+1, i=0 across epilogue!) before DPAS.
            int4 b_next = b_cur;
            if (i < 7u) {
                b_next = weights[(w_g + i + 1u) * 16u + lane];
            } else if (g + 1u < groups) {
                b_next = weights[(w_g + 8u) * 16u + lane];
            }
            #pragma unroll
            for (uint t = 0; t < tiles; ++t) {
                const short8 frag = a[((t * groups + g) * 8u + i) * 16u + lane];
                dot[t] = intel_sub_group_i8_i4_matrix_mad_k32(frag, b_cur, dot[t]);
            }
            b_cur = b_next;
        }

        // Late metadata load: overlaps with b_cur (g+1, i=0) already in flight from GDDR6!
        const uint meta = (base + g) * 16u + lane;
        const float sw = convert_float(scales[meta]);
        const float c  = bf(corr[meta]);
        float sa[2], sum[2];
        #pragma unroll
        for (uint h = 0; h < (tiles + 1u) / 2u; ++h) {
            const uint idx = min(h * 16u + lane, m - 1u) * groups + g;
            sa[h]  = act_scale[idx];
            sum[h] = bf(rs[idx]);
        }
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                const uint src = (t & 1u) * 8u + r;
                const float scale  = sub_group_broadcast(sa[t >> 1], src);
                const float rowsum = sub_group_broadcast(sum[t >> 1], src);
                acc[t][r] += (float)dot[t][r] * (scale * sw) + rowsum * c;
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < tiles; ++t)
        for (uint r = 0; r < 8; ++r)
            if (t * 8u + r < m) y[(t * 8u + r) * n + col] = acc[t][r];
}
```

---

### 2.3 Expected Winner Matrix & Dispatch Policy in `src/quant/qat_backend.{hpp,cpp}`

Based on BMG-G31 roofline & occupancy math, expect the B70 microbenchmark to land in one of two clean dispatch regimes:
1. **`M = 1..16` (`T = 1, 2`):** Candidate C (`linear_pipelined`, `128-GRF` if `0 B` spill else `256-GRF`, `linear_group_size = 32`, `0 B` SLM) — preserves `550 GB/s` at `M = 1` and eliminates the `N = 19,968` wave-2 tail in `128-GRF` mode.
2. **`M = 17..32` (`T = 3, 4`):** Empirical winner among Candidate A (`coop2x2`, `WG = 64`, `12.25 KiB` SLM), Candidate B (`coop2x1`, `WG = 32`, `4 KiB` SLM), and Candidate C (`linear_pipelined`). If small-`N` (`N <= 8,704`: `qkvg`, `o_proj`, `down_proj`) prefers Candidate A/B (`2×` thread occupancy!) while large-`N` (`N >= 19,968`: `mlp_gu`, `lm_head`) prefers Candidate A or C, dispatch on `(a.M, w.out_features)` inside `QatLinearBackend::gemm()` with **zero runtime telemetry/allocation overhead** (static `Kernel` handles created once in `QatLinearBackend::Impl`).

**CMake Build Integration (`CMakeLists.txt`):**
- If the winning `M = 25..32` kernel runs in `128-GRF` mode while `qat_gemv.cl` stays in `256-GRF` (or vice versa), add a second `ce_add_ocloc_kernel` call (e.g., `qat_gemv_128.hpp` / `SYMBOL qat_gemv_128 GRF_MODE 128 EXTRA_OPTIONS "-DCOOP_128 -cl-fp32-correctly-rounded-divide-sqrt"`).
- `cmake/ocloc_embed.cmake` enforces `spill_size == 0`, `slm_size <= 131072`, and exact `grf_count == GRF_MODE` at build time on BMG-G31.
- Remember to add `xpu::qat_gemv_128` (if created) to `hardware_contract()` in `tests/contract/test_qat_b70.cpp`, `binaries` in `apps/bench/bench_phase2.cpp`, and `scripts/audit-phase2.sh` so `release`/`diagnostic` SHA-256 parity covers **100%** of embedded modules.

---

## 3. Wide-Tree `W = 31` Tuning & Tree-Temperature Study

### 3.1 End-to-End `W = 31` (`M = 32`) Verification Checklist

Line-by-line audit confirms the speculative pipeline is **already architected for `W = 31`**, with only one test-coverage omission:

| File | Symbol / Limit | `W = 31` (`M = 32`) Status | Required Action |
|---|---|---|---|
| [spec_tree.hpp](../../include/ce/spec_tree.hpp) | `kMaxTreeRows = 32`, `uint32_t anc_mask[32]` | Validated (`bit 31` tested in `test_contracts.cpp:331`) | None |
| [dflash2.cl:170-231](../../src/kernels/opencl/dflash2.cl#L170-L231) | `dflash_build_wide_tree`: `frontier[32*16]`, `depth[32]`, `column[32]`, `children[32]`, `1u << (n+1)`, `1u << row`, `ctz()` | Zero OOB, zero signed-shift UB (`n=0..30`, `row=0..31`, all `uint`) | None |
| [dflash2.cpp:408](../../src/model/dflash2.cpp#L408) | `propose()`: `o.width <= 31 && o.width % 8 == 7` | `31 % 8 == 7` accepted | None |
| [dflash2.cpp:382](../../src/model/dflash2.cpp#L382) | `commit()`: `rows <= 32`, chunks in `B = 16` | Safe for up to 32 accepted bypass tokens | None |
| [kv_cache.hpp:33](../../src/model/kv_cache.hpp#L33) | `ring_slots = 2048 + kMaxTreeRows = 2080` | 32 uncommitted tree slots disjoint from 2,048 SWA history | None |
| [suffix_cache.cpp:74](../../src/model/suffix_cache.cpp#L74) | `merge()`: `protect |= 1u << i`, `drop |= 1u << i` | Safe for `tree.m == 32` (`i = 0..31`) | None |
| [spec_runner.cpp:46](../../src/model/spec_runner.cpp#L46) | `prefill()`: `width <= 31 && width % 8 == 7` | Accepted | None |
| [glimmer_runner.cpp:19](../../src/model/glimmer_runner.cpp#L19) | `batch = 32`, `ScratchPlanner{{}, 32}`, `readback[32*64]` | Pre-sized for `M = 32` | None |
| **[apps/verify/main.cpp:236](../../apps/verify/main.cpp#L236)** | `check_spec()`: `for (unsigned w : {7, 15, 23})` | **Missing `31`!** | **Update to `{7, 15, 23, 31}`** |
| [dflash2.hpp:24](../../src/model/dflash2.hpp#L24) | `DraftOptions::width = 23`, `tree_temp = 1.4f` | Keep until B70 shootout passes | **Promote `width = 31` + winning `tree_temp` ONLY if B70 acceptance gate passes** |

### 3.2 Draft Overhead Analysis (`W = 23 → 31`)

All heavy draft operations in `DFlash2Drafter::propose()` (`embed`, 5-layer `DBlaze-P8` forward, shared `202,048`-vocab `lm_head`, `dflash_topk16`, `bf16_linear(16, 256)`, `dflash_bigram_score`) are **strictly fixed at `B = 16` rows** independent of `W`.
- Only `dflash_build_wide_tree` (a single 16-thread workgroup) scales with `W`: its inner scan executes `W·(W+1)/2` double-precision comparisons — `276` at `W = 23` vs `496` at `W = 31` (`+220` compares + `8` log-softmax steps in 1 subgroup).
- **Measured/analytical delta:** **`< 0.02 ms`** (well below the `< 0.1 ms` budget) out of the `~8.0 ms` draft block. Widening `W = 23 → 31` adds 8 tree candidates virtually for free.

### 3.3 Tree-Temperature (`T_tree`) Study & Throughput Model

In `dflash_build_wide_tree`, `T_tree` divides the raw `unary + bigram` score prior to `log_softmax` (`lp`) and is **strictly isolated** from `TargetSampling::temperature` (`AGENTS.md` #6):
- At `W = 23`, `T_tree = 1.4` balances depth vs breadth (`τ = 6.78` greedy / `6.39` sampled).
- At `W = 31`, the 8 additional budget slots yield diminishing returns if placed at depth `10–15` (low cumulative survival probability) and much higher expected `τ` when spent on **rank-2/rank-3 sibling branches at depths `1–5`** — especially under `T = 1` (`top_k = 64, top_p = 0.95`) where target entropy is higher.
- **Required B70 Sweep (`ce-verify --bench-spec`):**
  - Control: `W = 23, T_tree = 1.4` (BestFirstTemp) + `W = 23` (ZE, `β = 0.25`)
  - Candidate grid: `W = 31` × `T_tree ∈ {1.4, 1.6, 1.8}` (BestFirstTemp) + `W = 31` (ZE, `β = 0.25`), for **both `T = 0` (greedy) and `T = 1` (sampled)**, copy off & copy on.
- **Throughput Target Economics (Meta INT4 QAT + `DBlaze-P8`):**
  - Baseline `W = 23`: `draft 7.99 + verify 37.27 + commit 1.73 = 46.99 ms` → `144.3 tok/s` (`T=0`, `τ=6.78`), `135.5 tok/s` (`T=1`, `τ=6.39`).
  - Opt-3 `W = 31` target: `draft ~8.01 + verify ~37.8–38.8 + commit ~1.75 = ~47.6–48.6 ms` (`+1.3–3.4%` round time) × `τ ≈ 7.20–7.40` (`T=0`) / `6.90–7.15` (`T=1`) → **`150–155+ tok/s` greedy** and **`144–149+ tok/s` sampled** (`+5–10%` net decode).

---

## 4. 5-Gate Kernel Contract & Planted Controls

Update [tests/contract/test_qat_b70.cpp](../../tests/contract/test_qat_b70.cpp) so every new/edited QAT kernel passes all 5 gates with retained planted defect controls:

| Gate | Exact Verification in `test_qat_b70.cpp` | Planted Defect Controls (Must Fail Red) |
|---|---|---|
| **Gate 1 (Non-Finite Parity)** | `NaN`, `+Inf`, `-Inf` in both `x` (`rows 4,5,6` in `edge_contract`) and `weight_offset` (`indices 3,6,9`) checked via `same_class()` against `ref_cpu::qat_matmul(..., QatMode::A8Bf16)` for **`M ∈ {1, 8, 16, 24, 25, 31, 32}`** (in fact full `M = 1..32` sweep!). | `"drop NaN"` (`close_to(0, NAN)` fails). |
| **Gate 2 (Repeatability & Guard Bytes)** | `5` bit-identical replays with `0xa5` 64-byte pre/post guards on `x`, `codes`, `scales`, `sums`, `y` + input immutability `memcmp` for every `M ∈ {1..32}`. | `"clobber guard"` (`w.data[-1] = 0`). |
| **Gate 3 (Edge Shapes & Bit-Exact Cross-`M`)** | Test `K ∈ {256, 768, 6656}`, **odd & even `N/16`** (`N ∈ {16, 48, 144}` plus stacked `{4096, 256, 256, 4096}` = `8,704` and `{19968, 19968}` = `39,936`, plus `N = 6,656, K = 19,968` `down_proj`!), and assert **`memcmp(y_M, y_512) == 0`** (bit-identical to `qat_gemm` across all `M ∈ {1..32}`) AND `|y - expected| <= 2e-5 + 2e-6*|expected|` vs FP64 `ref_cpu::qat_matmul`. | `"missing group correction"` (`close_to(0, 1)`), `"wrong sign bit"` (`w.data[0] ^= 8`). |
| **Gate 4 (FP32 Accumulation Proof)** | Run `gate4_accumulation` (`~2^20` cancellation stress, `K = 2^20` within-group & across-group) explicitly on **`M = 1`, `M = 24`, `M = 25`, and `M = 32`** (not just `M = 1`!) so every new `M = 25..32` kernel path proves true FP32 group accumulation. | `"bf16 accumulator"` (truncating accumulator fails `gate4_accumulation`). |
| **Gate 5 (BMG-G31 Hardware Limits & Binary Parity)** | `gate5_hardware(bin)` on `repack_qat`, `qat_gemv`, `qat_gemv_128` (if added), `qat_stream`, `qat_gemm`: **`spill_bytes == 0`**, `slm_bytes <= 65536` (`≤ 128 KiB`), exact `grf_mode ∈ {128, 256}`, AND `scripts/audit-phase2.sh` verifying byte-identical `.zebin` SHA-256 between `release` (`CE_ENABLE_TELEMETRY=0`) and `diagnostic` (`CE_ENABLE_TELEMETRY=1`). | `"register spill"` (`bin.spill_bytes = 64` fails `gate5_hardware`). |

> **Extend `apps/bench/bench_phase2.cpp`:** Add `25` and `31` to `rows[]` (or add a dedicated Opt-3 QAT sweep covering `M ∈ {1, 8, 16, 24, 25, 31, 32}` across `N ∈ {6656 (K=4096), 8704 (K=6656), 6656 (K=19968), 19968 (K=6656), 39936 (K=6656)}`) so every real Muse Glimmer 1.5 linear shape is timed with 52 ns hardware timestamps and `backend_bit_exact: true`.

---

## 5. Exact Sequential B70 A/B Benchmark & Acceptance Gate

### 5.1 Pre-Flight Hygiene on `compute-b70` (`<user>@<b70-host>`)

Before every measurement window:
1. Verify zero GPU contention (`ss -tlnp | grep :8000`, `ps aux | grep xe-serve`, Sysman free VRAM `>= 24 GiB`).
2. Build **both** `release` and `diagnostic` presets cleanly (`0` warnings, `0 B` spill enforced by `ocloc_embed.cmake`), run `ctest --preset release && ctest --preset diagnostic`, and verify `.zebin` SHA-256 parity (`scripts/audit-phase2.sh`).
3. Record all mandatory receipt fields: `gpu_mhz`, `power_w`, `temp_c` (package & VRAM), `tokens_per_s_pooled`, `tokens_per_s_median`, `tau`, `draft_ms`, `verify_ms`, `commit_ms`, and `token_sha256`.

### 5.2 Three-Stage Sequential A/B Benchmark Plan

#### Stage 1 — Microbenchmark Candidate Shootout (`test_qat_b70` + `ce-bench --phase2`)
1. Run baseline (current `HEAD` `qat_gemv.cl`) and each candidate (`A: coop2x2 128-GRF`, `B: coop2x1 128-GRF`, `C: pipelined 128/256-GRF`) sequentially back-to-back on `compute-b70`:
   ```bash
   ./build/release/test_qat_b70
   ./build/release/ce-bench --phase2 --json /tmp/opt3-stage1-<variant>.json
   ```
2. Compare `M = 1, 8, 16, 24, 25, 31, 32` raw & end-to-end median ms on `N = 19,968`, `N = 8,704`, `N = 6,656 (K = 19,968 down_proj)`, and `N = 39,936 (mlp_gu)`.
3. Lock in the winning dispatch rule in `QatLinearBackend`, delete losing experimental kernels, and re-run both `release` and `diagnostic` CTests.

#### Stage 2 — Full 52-Layer Verify Wall Time (`M = 16, 24, 32`)
Measure full 52-layer + 202,048-vocab `lm_head` + `topk64` graph-replay `verify_rows` wall time (using the same 4×4 coding-chat protocol from [p4-qat-vs-exl3-shootout.md](../benchmarks/p4-qat-vs-exl3-shootout.md), plus a 1-step regular-list event profile comparing `Linear`, `Attention`, `Seams`, `Head + ranking` at `M = 24` vs `M = 32` to confirm zero non-linear regressions).

#### Stage 3 — 4-Domain `W = 23` vs `W = 31` Speculative Decode Shootout & Parity Gate
Run exact parity first (now covering `W ∈ {7, 15, 23, 31}`):
```bash
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B-INT4
d=$r/DBlaze-P8
./build/release/ce-verify --check-spec-parity "$m" --drafter "$d" --max-tokens 64
```
Then run the 4-domain suite (exact same 4 prompts from [p4-speculative.json](../benchmarks/p4-speculative.json): math, coding, JSON edit, prose; `max-tokens 256`, `kv bf16`, `seed 42`, `top-k 64`, `top-p 0.95`, `--warmup`):
```bash
for ttree in 1.4 1.6 1.8; do
  ./build/release/ce-verify --bench-spec "$m" --drafter "$d" \
      --warmup --kv bf16 --max-tokens 256 --seed 42 \
      --tree-temp "$ttree" --top-k 64 --top-p 0.95 < /tmp/opt3-trials.txt \
      > "/tmp/opt3-spec-t${ttree}.jsonl"
done
```
Where `/tmp/opt3-trials.txt` runs `width ∈ {0 (serial), 23, 31}` × `temperature ∈ {0, 1}` × `ze ∈ {0, 1}` × `suffix_copy ∈ {0, 1}` across all 4 domains. Verify **every single speculative trial's `token_sha256`** matches its corresponding serial (`width = 0`) hash bit-for-bit!

---

### 5.3 Hard Acceptance Gate (All Must Pass to Merge Opt-3)

| # | Metric | Pass Criterion |
|---:|---|---|
| **1** | **5-Gate Contract & Spill** | `0 B` register spill on all production modules; `SLM <= 128 KiB`; 100% CTest pass in both `release` and `diagnostic`; byte-identical `.zebin` SHA-256 across presets. |
| **2** | **Bitwise Parity** | `test_qat_b70` `memcmp(y_M, y_512) == 0` for all `M ∈ {1..32}`; `--check-chunk-parity` pass; `--check-spec-parity` **100% pass** including `W = 31` (`T = 0` & `T = 1`, BestFirst & ZE, copy off & on); all 4-domain shootout trials match serial `token_sha256` bit-for-bit. |
| **3** | **Microbenchmark Cliff Flattened** | Raw latency jump `(M=25 / M=24) - 1` and `(M=32 / M=24) - 1` **`< 3.0%`** on both `N = 19,968` and `N = 8,704` (down from `+7.6%–19.0%`), with **zero regression (`≤ +1%`)** on `M ∈ {1, 8, 16, 24}`. |
| **4** | **Full 52L Verify Wall Time** | `M = 32` full 52L verify latency within **`+1.5 ms` (`≤ +4.0%`)** of baseline `M = 24` (`37.27 ms`), and `M = 24` itself `≤ 37.27 ms`. |
| **5** | **Net Speculative Decode Win** | Pooled 4-domain `W = 31` (at winning `T_tree`) beats baseline `W = 23` (`144.29 tok/s` greedy / `135.46 tok/s` sampled) by **`≥ +4%` greedy and `≥ +5%` sampled** (target **`+5–10%`**), with draft latency delta `< 0.1 ms`. |
| **6** | **Receipt Published** | Save complete JSON receipt (`docs/benchmarks/opt3-m32-w31.json`) + concise markdown summary (`docs/benchmarks/opt3-m32-w31.md`) with measured MHz, board W, package/VRAM °C, pooled & median tok/s, `τ`, and `token_sha256`. |
