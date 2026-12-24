# Arclight B70 Optimization Findings Ledger (Tracks 0–4)

Started: 2026-12-23 UTC · Base commit: `0097b7b` · Hardware: Intel Arc Pro B70 (`BMG-G31`) on `compute-b70` (`<user>@<b70-host>`) · Model: Meta Muse Glimmer 1.5 30B INT4 QAT + DBlaze-P8 · KV: `q4_g64`.

All B70 runs execute with `ce-serve` in zero-VRAM standby (`POST /v1/unload`, `43,835,392` B idle = `0 B` above baseline), serialized one GPU job at a time.

---

## Track 0 · Baseline Hardware Profile & Exit Attribution

Source receipt: [track0-profile-q4g64.json](track0-profile-q4g64.json) (`diagnostic` build `ce-profile-track0`, 52 ns hardware kernel timestamps, `0` event overflows).

### 0.1 Target Verify Scaling Across Context Length (`q4_g64`, 52L + `lm_head`)

| Context (`pos`) | `M=1` graph (ms) | `M=24` graph (ms) | `M=32` graph (ms) | `M=24` Global Attn + Merge (ms) | `M=24` SWA Attn + Merge (ms) | `M=24` All 52L Linears + Head (ms) | `M=24` `topk64` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `156` | `27.27` | `33.59` | `37.07` | `0.57 + 0.06 = 0.63` | `1.54 + 0.18 = 1.72` | `28.00` | `0.97` |
| `512` | `27.91` | `39.09` | `44.96` | `1.43 + 0.12 = 1.55` | `3.82 + 0.45 = 4.27` | `28.87` | `0.97` |
| `2,048` | `29.21` | **`54.22`** | **`65.08`** | `~6.0 + 1.8 = ~7.8` | `~10.9 + 5.8 = ~16.7` | `~27.6` | `0.97` |
| `16,384` | `30.70` | **`85.31`** | **`109.80`** | **`36.09 + 1.95 = 38.03`** | **`10.99 + 5.88 = 16.87`** | `27.17` | `0.97` |

**Major discovery:** At `16K, M = 24`, attention explodes to **`54.90 ms` (64.6% of the entire 85.0 ms 30B forward pass!)** — `38.03 ms` in the 13 global `Q4_g64` layers alone (for only `61.3 MB` of KV cache = `0.11 ms` of GDDR6 bandwidth!) plus `16.87 ms` in the 39 SWA layers (`5.88 ms` solely in `gqa_attn_split_merge_swa` reading the `3.99 GB` `parts` buffer!). At `M = 32, 16K`, attention hits **`76.73 ms` (70.1% of the pass)**.

### 0.2 DBlaze-P8 Drafter Breakdown (`pos = 156` vs `pos = 2,048`)

| Stage | `pos = 156` (ms) | `pos = 2,048` (ms) | Notes |
|---|---:|---:|---|
| **`dflash_attn_noncausal` (5L)** | `0.488` | **`5.909`** | **12.1× blowup (+5.42 ms)** — becomes 48.4% of drafter at mature context! |
| `qat_linear_s8s4_2` (MLP gate/up/down, S4) | `1.979` | `1.984` | 10× gate/up (`1.327`) + 5× down (`0.652`) |
| `qat_linear_s8s4_2` (`lm_head`, 16 rows) | `1.228` | `1.227` | 693 MB target head |
| **`dflash_topk16` (16 rows)** | **`0.956`** | **`0.956`** | Almost as slow as 693 MB `lm_head`! Combined w/ target `topk64` = **`1.92 ms/round`**! |
| `dflash_linear_s8` (S8 conv/k/v/q/o) | `1.543` | `1.535` | `k/v` (`@32x1`, 25% XVEs!) takes `0.478 ms`, `conv` (`@52x1`) `0.481 ms` |
| Other (`quant`, `conv`, `rope`, `selector`, etc.) | `0.605` | `0.605` | `qat_quant_g256` called 36× (`0.149 ms`) |
| **Total GPU / Wall (`propose`)** | **`6.80` / `8.08`** | **`12.22` / `13.46`** | **+5.42 ms mature-context cliff** |

### 0.3 Cold Prefill Breakdown (`q4_g64`, `4K` and `16K`)

| Length | Target Only (ms / tok/s) | With Drafter (ms / tok/s) | Drafter Delta (ms) | Syncs | Dominant Target Stages (`16K`) |
|---:|---:|---:|---:|---:|---|
| `4,096` | `2,033.6` (`2,014.2`) | `2,390.7` (`1,713.3`) | **`+357.1`** | `4 → 260` | `qat_gemm`: `1,239 ms`; `gqa_attn_prefill`: `466 ms` |
| `16,384` | `10,583.5` (`1,548.1`) | `12,049.3` (`1,359.7`) | **`+1,465.8`** | `44 → 1,040` | `gqa_attn_prefill` (`2,764` global + `1,602` SWA = **`4,366 ms`, 41.2%**); `qat_gemm`: `4,911 ms` (`46.4%`); `qat_quant`: `450 ms`; `seams`: `682 ms`; `pack_attn_kv`: only **`10.2 ms`**! |

**Under-occupancy smoking gun in draft commit (16K):** `dflash_linear_s8@32x1` (`10× K/V`, `69 MB/group`, 64 SGs = 25% XVEs) took **`489.3 ms`** — **SLOWER** than `fc` (`@208x1`, `225 MB/group`, 3.2× more weights!) at **`428.1 ms`**, plus ~`440 ms` pure sync overhead across 1,024 flushes!

### 0.4 Multi-Client `B = 1 / 2 / 4` Stage Breakdown (`pos = 156`)

| Batch | Width | `propose_ms` | `batch_forward_ms` (`gpu` + `host_append`) | `compact_ms` | `draft_commit_ms` | `total_round_ms` |
|---:|---:|---:|---|---:|---:|---:|
| `B = 1` | `W23` | `7.55` | `34.94` (`34.21 + 0.73`) | `0.009` | `1.32` | **`43.93`** |
| `B = 2` | `W15` | **`14.97`** | `39.39` (`38.47 + 0.93`) | `0.021` | **`2.65`** | **`57.21`** |
| `B = 4` | `W7` | **`29.68`** | `40.53` (`39.24 + 1.30`) | `0.044` | **`5.18`** | **`75.48`** |

**Confirmed:** At `B = 4`, serial `propose` (`29.68 ms`) + serial `commit` (`5.18 ms`) consume **`34.86 ms` (46.2% of the entire round!)** — `+26.0 ms` of redundant serial work over `B = 1`.

### 0.5 4-Domain Speculative Exit Attribution & Prose Oracles (`W = 23`, `q4_g64`)

| Case | Rounds | `depth_15` | `eos/lim` | `in_top16_pruned` | `missing_top16_in_3168` | `S1 cond_top16` (`top64`) | `missing_3168` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `T0 coding` | 11 | 4 | 1 | 4 | 2 | 0 (1) | 0 |
| `T0 edit` | 12 | 6 | 1 | 4 | 1 | 1 (1) | 0 |
| `T0 math` | 23 | 5 | 1 | 15 | 2 | 1 (1) | 0 |
| **`T0 prose`** | **62** | 4 | 1 | **21** | **30** | **7 (17)** | 6 |
| `T1 coding` | 17 | 4 | 1 | 8 | 2 | 1 (1) | 2 |
| `T1 edit` | 14 | 6 | 1 | 6 | 1 | 1 (1) | 0 |
| `T1 math` | 26 | 3 | 1 | 19 | 3 | 0 (3) | 0 |
| **`T1 prose`** | **78** | 3 | 1 | **27** | **44** | **8 (25)** | 3 |

- **Anchor-Cutback DP Oracle (`T0 prose`):** `greedy_rounds = 62`, `oracle_rounds = 62` → **Falsified (0 rounds saved); dropped!**
- **S1 Conditional Tile-Candidate Rescue:** **Confirmed!** On prose, `53%` (`T=0`) to `59%` (`T=1`) of real misses sit inside the `3,168` discarded Stage-1 tile candidates, and **7 (`T=0`) / 8 (`T=1`)** jump directly into conditioned top-16 (17 / 25 into top-64) once scored with the parent's predecessor vector.

---

*(Tracks 1–4 A/B measurements and Astra cross-reference reviews will be appended below as each track completes.)*

---

## Track 1 · Cold Prefill & Serving Hygiene (Verified on B70)

Implemented: 1A dead draft prefill skip (`skip_dead_commit`), 1B grouped surviving prefill draft commits (`commit_contiguous`, persistent `seq_indices`), 1C terminal Layer-51 512-col `[K, V]` slice pruning (`kv_store_only` with `h < 2` norm/RoPE guard), 1D empty-split attention sentinel (`glimmer_attn.cl`), 1E dynamic `256`-tok prefill chunks while another slot decodes (`scheduler.cpp`), 1F `TCP_NODELAY`, reusable `8.125 MiB` draft staging buffer, lock-free immutable `shared_ptr` `PrefixCache` RAM leases + unlocked disk load/spill/fsync, and stable per-session/per-KV-generation `FusedSpecRound` graph retention.

Receipts: [track1-full-prefill-q4g64.json](track1-full-prefill-q4g64.json), [track1-opt5-http.json](track1-opt5-http.json).

### 1.1 Measured B70 A/B Results

| Metric | Baseline (`Track 0` / `combined-opt1245`) | **Track 1 Live B70** | Delta | Parity / Audit |
|---|---:|---:|---:|---|
| **4K `q4_g64` Cold Speculative Prefill** | `2,390.7 ms` (`1,713 tok/s`, `+357.1 ms` draft) | **`2,174.6 ms` (`1,884 tok/s`, `+139.5 ms` draft)** | **`-216.1 ms` (`+9.9%`)** | `--check-prefix-parity` 100% pass |
| **16K `q4_g64` Cold Speculative Prefill** | `12,049.3 ms` (`1,360 tok/s`, `+1,465.8 ms` draft) | **`10,444.8 ms` (`1,569 tok/s`, `+131.5 ms` draft)** | **`-1,604.5 ms` (`+15.4%`, draft `11.1×` smaller!)** | Bit-exact ring & snapshot parity |
| **4K / 16K `BF16` Target-Only Prefill** | `1,978.07` / `1,508.30 tok/s` | **`2,005.65` / `1,550.87 tok/s`** | **`+1.4%` / `+2.8%`** | Exact archived Phase 4 SHA-256 (`f0add6...`, `f8f104...`) |
| **Mixed 16K `coding` p99 / max ITL gap** | `363.88 ms` / `367.77 ms` | **`171.02 ms` / `174.96 ms`** | **`-53.0%` (`-192.9 ms`!! `< 250 ms` goal crushed)** | Exact SHA-256 |
| **Mixed 16K `long` Concurrent TTFT** | `12,411.0 ms` | **`10,933.9 ms`** | **`-1,477.1 ms` (`-11.9%`)** | Exact SHA-256 |
| **HTTP B4 Greedy / Sampled** | `185.94` / `150.36 tok/s` | **`187.12` / `151.62 tok/s`** | `+0.6%` / `+0.8%` | 42/42 hashes exact |
| **Zero-Cost & Contract Gates** | 19/19 B70, 22/22 zebin | **19/19 release + 19/19 diagnostic, 22/22 zebin byte-identical, 0 telemetry symbols, 0 B spill, 0 B standby delta** | **PASS** | All 5 gates + planted controls |

---

## Track 2 · End-to-End Batched Multi-Slot Speculation & Stacked Draft Projections (Verified on B70)

Implemented: 2A load-time stacked draft `commit_kv [10240×6656]`, active `qkv [6144×6656]`, active `gate_up [39936×6656]`, templated `dflash_linear_s8_{1,2,4}`, precomputed exact `draft_inv_freq[64]`; 2B paired 32-row whole-backbone `propose_batch` with `t % slot_rows` isolated grouped-conv + single packed reachable `lm_head` (`28`/`30` rows); 2C batched `commit_slot_trees` + `commit_batch`; 2D tail-aware `B = 3` `[W15, W7, W7]` width assignment.

Empirical BMG-G31 NEO `26.44` findings logged during Track 2:
- Integer-to-pointer casts from struct fields misdirect on some BMG-G31 allocations → typed `global` pointer kernel args are required and verified 0-spill.
- Long command lists mixing copies and multi-chunk kernels require explicit chunk-boundary flushes on NEO `26.44` for deterministic visibility.

Receipt: [track2-opt5-http.json](track2-opt5-http.json).

### 2.1 Measured B70 A/B Results (HTTP Continuous Batching, `q4_g64` + Suffix Copy)

| Workload | Baseline (`combined-opt1245`) | Opt-5 Goal | **Track 2 Live B70** | Delta vs Baseline |
|---|---:|---:|---:|---:|
| **B = 1 Greedy (`W23`)** | `156.96` (`med 226.0`) | — | **`158.58` (`med 230.4`)** | **`+1.03%`** (`coding` `309.6 tok/s`) |
| **B = 2 Greedy (`W15`)** | `173.28` (`med 203.6`) | **`180`** | **`180.26` (`med 215.4`)** | **`+4.03%` (Goal beaten!)** (`math+coding` `299.85`) |
| **B = 4 Greedy (`W7`)** | `185.94` | **`200`** | **`207.15`** | **`+11.41%` (Goal smashed!)** |
| **B = 1 Sampled (`T=1`)** | `121.51` | — | **`123.99` (`med 175.4`)** | **`+2.04%`** |
| **B = 2 Sampled (`T=1`)** | `139.59` | — | **`146.11` (`med 175.4`)** | **`+4.67%`** (`math+coding` `241.71`) |
| **B = 4 Sampled (`T=1`)** | `150.36` | — | **`169.78`** | **`+12.91%` (`+19.4 tok/s`!)** |
| **Mixed 16K `coding` p99 / max ITL** | `363.88` / `367.77 ms` | `< 250 ms` | **`165.87` / `169.74 ms`** | **`-54.4%` (`-198 ms`)** |
| **Mixed 16K `long` TTFT** | `12,411.0 ms` | — | **`10,815.4 ms`** | **`-1,595.6 ms` (`-12.9%`)** |
| **Parity & Audit** | 18/18 spec, 42/42 HTTP | 100% | **18/18 spec parity, 19/19 B70 tests (rel+diag), 42/42 HTTP hashes exact, 22/22 zebin byte-identical, 0 telemetry symbols, 0 B spill, 0 B standby delta** | **PASS** |

---

## Track 3 · Core GPU Kernels — Decode, Long-Context, Selection & Prefill FA2 (Verified on B70)

Implemented by `pi/opencode-go/kimi-k3.2-flash` (`max` thinking) in two focused sub-tracks plus a post-profile SWA dispatch fix:
- **3A-1 Selection (`lm_head.cl`, `dflash2.cl`):** Greedy `logit_softcap_top1` + `logit_top1_merge` (wired into `PredictionOutput::Argmax` and greedy `FusedSpecRound`); certified `N1` `logit_softcap_topk64_cert` (5-entry Stage-1 + 15-slot atomic-free repair); certified `dflash_topk16_cert` (`K=16, r=4`, 32-bit `dwin16` reductions).
- **3A-2 Target Attention (`glimmer_attn.cl`, `kv_cache.cpp`):** `N5` single-`exp` `add()` (0-ULP vs two-`exp` over 200k states); `G6` `gqa_attn_decode_splitkv_g64_coop` (`WG=64`, 4 SGs sharing 16-head Q4_g64 K/V via 8 KiB SLM, 0-ULP); `N2` `gqa_attn_swa_fused_slm` (`WG=128`, 8 SGs, 16.6 KiB SLM, 0-ULP) — post-3A timestamps caught a `+1.11..+2.59 ms` regression at `M=24` vs `-1.71 ms` win at `16K M=32`, fixed by gating `swa_slm` to `rows > 24 && splits >= 128u`.
- **3A-3 Draft DPAS Attention (`dflash2.cl`, `dflash2.cpp`):** `dflash_attn_dpas_splitkv`/`_round`/`_pair` (`WG=64`, 4 SGs, 24 KiB SLM, BF16 XMX DPAS, fixed `splits=16`, scalar unrolled partial stores avoiding BMG-G31 IGC `vstore8` mis-store quirk) + `dflash_attn_dpas_merge`.
- **3B-1 `N6` Cooperative Prefill FlashAttention-2 (`glimmer_attn.cl`, `kv_cache.cpp`):** `gqa_attn_prefill` upgraded to `WG=256` (16 SGs, 16 query rows/WG, 100% 256-GRF occupancy = 32 SGs/core), register-resident BF16 Q (`q_frag[8]`), double-buffered `short16` SLM KV tiles, fast unmasked interior + exact masked boundary path, 64 KiB union SLM, `memcmp == 0` vs `gqa_attn_prefill_ref`.
- **3B-2 Wide Producer-Side QAT Prequant (`glimmer_seams.cl`, `glimmer_runner.cpp`):** `swiglu_qat_prequant_prefill` & `attn_gate_qat_prequant_prefill` (`WG=128`, 2 KiB SLM, 128-GRF, `memcmp == 0` vs reference + `prepare_input`).

Receipts: [track3a-kernels-q4g64.json](track3a-kernels-q4g64.json), [track3-final-kernels-q4g64.json](track3-final-kernels-q4g64.json), [track3-cli-w23.json](track3-cli-w23.json), [track3-opt5-http.json](track3-opt5-http.json), [track3-prefill-q4g64.json](track3-prefill-q4g64.json), [track3b-prefill-bf16.json](track3b-prefill-bf16.json).

### 3.1 Measured Kernel & Prefill Speedups on B70

| Kernel / Workload | Track 0 Baseline | **Track 3 Live B70** | Speedup / Delta |
|---|---:|---:|---|
| **Draft Attention `pos=2,048` (5L)** | `5.909 ms` | **`0.356 ms`** | **`16.6×` faster** (`-5.55 ms`! Cliff gone!) |
| **Total Drafter `propose` (`pos=156` / `2,048` GPU)** | `6.80` / `12.22 ms` | **`4.93` / `5.20 ms`** | **`1.38×` / `2.35×` faster** (`-7.02 ms` at 2K) |
| **Draft `topk16` (16 rows) / Target `topk64` (`M=24`)** | `0.956` / `0.970 ms` | **`0.149` / `0.281 ms`** | **`6.4×` / `3.5×` faster** (`-1.50 ms/round`) |
| **Target `16K M=24` (`q4_g64` graph / Global Q4)** | `85.31` / `36.09 ms` | **`80.96` / `30.54 ms`** | **`-4.35 ms`** (`G6` saved `-5.55 ms`) |
| **Target `16K M=32` (`q4_g64` graph / Global Q4)** | `109.80` / `52.28 ms` | **`97.00` / `41.53 ms`** | **`-12.80 ms` (`-11.7%`!)** (`G6` + `N2` SWA) |
| **Target `156 M=24` (`q4_g64` graph)** | `33.59 ms` | **`33.12 ms`** | **`-0.47 ms`** (SWA gate removed M=24 regression) |
| **16K `q4_g64` Prefill Attn (`gqa_attn_prefill`)** | `4,366.0 ms` | **`893.7 ms`** | **`4.89×` faster (`-3,472 ms`!)** |
| **4K `q4_g64` Cold Speculative Prefill** | `2,390.7 ms` (`1,713 tok/s`) | **`1,678.7 ms` (`2,440.0 tok/s`)** | **`+42.4%` (`-712 ms`; draft delta `+71.3 ms`)** |
| **16K `q4_g64` Cold Speculative Prefill** | `12,049.3 ms` (`1,360 tok/s`) | **`6,885.1 ms` (`2,379.6 tok/s`)** | **`+75.0%` (`-5.16 s`!! draft delta `+90.4 ms`)** |
| **4K `BF16` Target Prefill (`ce-verify`, 6-rep AB/BA)** | `2,043.8 ms` (`2,004 tok/s`) | **`1,651.6 ms` (`2,484.5 tok/s`)** | **`+24.0%` vs Track 1** (6/6 exact `f0add6bf...`) |
| **16K `BF16` Target Prefill (`ce-verify`, 6-rep AB/BA)** | `10,600.3 ms` (`1,546 tok/s`) | **`7,077.0 ms` (`2,316.0 tok/s`)** | **`+49.8%` vs Track 1 (`-3.52 s`!)** (6/6 exact `f8f10442...`) |

### 3.2 Measured End-to-End Decode & HTTP Serving Throughput (Cumulative Tracks 1–3)

| Workload | Baseline (`combined-opt1245`) | Track 2 | **Track 3 Live B70** | Cumulative Delta vs Baseline |
|---|---:|---:|---:|---:|
| **CLI W23 Greedy (`BF16 KV`, 4-domain)** | `156.41 tok/s` | — | **`166.64 tok/s`** (`40.68 ms/rd`) | **`+6.54%`** (4/4 exact SHA-256) |
| **CLI W23 Sampled (`T=1`, `BF16 KV`)** | `146.65 tok/s` | — | **`155.63 tok/s`** (`41.05 ms/rd`) | **`+6.12%`** (4/4 exact SHA-256) |
| **HTTP B = 1 Greedy (`W23`, `q4_g64`)** | `156.96` (`med 226.0`) | `158.58` | **`168.25` (`med 241.57`)** | **`+7.19%`** (`coding 324.7`, `prose 101.3`) |
| **HTTP B = 2 Greedy (`W15`, `q4_g64`)** | `173.28` (`med 203.6`) | `180.26` | **`189.69` (`med 225.71`)** | **`+9.47%`** (`math+coding 313.1`) |
| **HTTP B = 4 Greedy (`W7`, `q4_g64`)** | `185.94` | `207.15` | **`221.09`** | **`+18.90%` (`+35.15 tok/s`!!)** |
| **HTTP B = 1 Sampled (`T=1`, `q4_g64`)** | `121.51` | `123.99` | **`129.81` (`med 183.43`)** | **`+6.83%`** |
| **HTTP B = 2 Sampled (`T=1`, `q4_g64`)** | `139.59` | `146.11` | **`154.56` (`med 184.84`)** | **`+10.72%`** |
| **HTTP B = 4 Sampled (`T=1`, `q4_g64`)** | `150.36` | `169.78` | **`179.98`** | **`+19.70%` (`+29.62 tok/s`!!)** |
| **Mixed 16K `coding` p99 / max ITL** | `363.88` / `367.77 ms` | `165.87` / `169.74 ms` | **`147.92` / `149.46 ms`** | **`-59.3%` (`-216.0 ms`!!)** |
| **Mixed 16K `long` Concurrent TTFT** | `12,411.0 ms` | `10,815.4 ms` | **`7,752.0 ms`** | **`-37.5%` (`-4,659 ms`!!)** |
| **Hardware & Isolation Audit** | 19/19 B70 | 19/19 B70 | **19/19 rel + 19/19 diag, 22/22 `.zebin` byte-identical, 0 B spill across all modules, 0 telemetry symbols, 0 B standby delta, 8/8 CLI + 39/39 HTTP exact SHA-256** | **PASS** |

---

## Track 4 · Speculative Rescue Gate, Full-Endpoint/Unaligned Prefix Caching & Short-Prompt S4 Prefill (Verified on B70)

Implemented on top of Tracks 0–3B uncommitted state (preserved in full). All B70 measurements run with `ce-serve` on `:8000` untouched in zero-VRAM standby and temporary benchmark servers on `:18080` serialized one GPU job at a time. S1-A (`CE_DFLASH_S1A=1` / `set_s1a_rescue`) and S4 (`CE_SHORT_S4=0` / `set_decoupled_short_prefill`) retain clean host dispatch toggles for A/B reproducibility.

### 4A · `S1-A` Depth-1 Anchor-Conditioned Tile-Candidate Rescue — **EMPIRICALLY FALSIFIED FOR PRODUCTION DEFAULT**

Implemented `dflash_d1_cond_s1` (`WG=256`, 198 WGs/slot, 32-bit `dwin16` unary top-16 per 1024-token tile, `w = bf(pred[anchor]) * hp` computed once per WG, 16 subgroups each scoring one tile winner's conditioned `cond = raw + dot(w, succ[id])`, per-tile conditioned sort), `dflash_d1_cond_s1_round` (reads `rs->anchor` on device; graph-safe for `FusedSpecRound`), and `dflash_d1_cond_merge` (1 WG per slot, `dwin16` merge on `cond_score`, writes `{raw_unary_logit, id}` into depth-1 `top` row so `dflash_bigram_score` and `dflash_build_wide_tree` run completely unchanged with zero double-addition; depths `2..15` keep `dflash_topk16_cert`). Stage-1 scratch reuses `partial` (`<= 4` slots use `202.7 KiB` of the `811 KiB` `partial` allocation; zero new device allocations).

- **Contract & Parity:** Dedicated 5-Gate tests in `test_dflash2_b70` pass (`d1` FP64 conditioned oracle `memcmp == 0` on `top` and per-tile `partial` cond/raw across `S=1..4`, `pitch=V/202112` padding poison, offsets, ties/±0, non-finite classes, `hp=0` legacy `dflash_topk16` equality, `_round` dynamic `rs->anchor` parity, 5-run repeatability + guards + input integrity, `2^20` cancellation proof, rank/predecessor/guard/narrow-precision planted controls). Live `test_dflash2_b70` smoke (`DBlaze-P8` + QAT target head) passes with S1-A ON and OFF (`propose` == `propose_batch` bit-identical). `ce-verify --check-spec-parity` **18/18** with S1-A ON.
- **5-Gate Hardware on `dflash2` module:** All 37 kernels have `0 B` register spill (`spill_size` absent/0 across `.ze_info`); `dflash_d1_cond_s1` SLM `1,408 B`, `_round` SLM `1,408 B`, `merge` SLM `128 B`, GRF `256` each.

Receipt: [track4-s1a-ab.json](track4-s1a-ab.json). 4-domain CLI W23 (`T=0` & `T=1`, BF16 KV, `combined-opt1245` prompts, `--max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95`, 2 OFF and 2 ON runs in ABBA order):

| Metric | S1-A OFF (`Track 3` control) | S1-A ON | Verdict |
|---|---:|---:|---|
| `token_sha256` parity vs `track3-cli-w23.json` | **8/8 exact (all runs)** | **8/8 exact (all runs)** | Lossless greedy & `T>0` distribution |
| Greedy `T=0` pooled tok/s | **`166.49`** (`166.47`, `166.50`) | `166.25` (`166.25`, `166.25`) | **`-0.14%` regression** |
| Greedy `T=0` mean `tau` / prose tok/s | `8.1081` / `106.14` | `8.1081` / `106.00` | **Zero `tau` gain; prose `-0.13%`** |
| Sampled `T=1` pooled tok/s / prose | `155.51` / `87.43` | `156.43` / `87.30` | Pooled `+0.59%` (coding tree shift), prose down |
| Combined pooled across `T=0`+`T=1` | `160.69` | `161.08` (`+0.25%`) | Within noise |
| Mean round time (`T=0`) | `40.759 ms` | `40.819 ms` (`+0.06 ms`) | Extra dispatch overhead |

**Decision:** S1-A is **disabled in production dispatch by default** (`s1a = false`). Depth-1 candidate rescue added kernel time without increasing greedy accepted tokens (`tau` flat) and regressed greedy pooled and prose throughput; the `+0.25%` combined figure is noise driven only by a `T=1` coding tree-composition shift. Verified kernels and tests remain in tree and can be re-enabled via `CE_DFLASH_S1A=1` or `drafter.set_s1a_rescue(true)`.

### 4B · Full Prompt Endpoint Caching, Unaligned Multi-Turn Discovery, Text Front-End (Verified on B70)

- **Full endpoint caching:** `PrefixSnapshot` adds `has_prediction` and `std::array<TopToken, 64> prediction_top` (`512 B`; included in `payload_bytes()` when set). Disk spill format cleanly versioned to **CEPC v2** (header field 7 stores `has_prediction`, 512 B prediction block hashed and authenticated; v1 and unknown versions rejected — tested including a v1 file with recomputed valid BLAKE3 digest and v3/v99/version-byte corruption controls). `engine_adapter` `lookup` probes full `N` when `!sampling(cfg, req).needs_logits()` and `N-1` otherwise. `step_prefill_chunk` restores `N` + `prediction_top` and draws `first` on host via `target_draw` with **zero GPU target forward passes**, updating `s.suffix` identically to cold prefill. Cold saves keep aligned `boundary` (`A > 0`) and endpoint `N` (with `has_prediction`/`prediction_top`) and skip redundant `N-1` for bounded sampling (`full == false`); `full` keeps `last` (`N-1`) saves so `--check-prefix-parity` `ram_full`/`nvme_full` `N-1` expectations pass. `GlimmerRunner::cached_prefill` supports the matching `!full` full-endpoint 0-pass path and stores `prediction_top` on `RepeatAndBoundary`. `test_graph_b70` updated to assert the full-endpoint `N` hit and verifies bit-identical decode `same_path` afterwards.
- **Unaligned multi-turn discovery:** `PrefixCache::Impl` indexes unaligned admitted endpoints (`seq_len % block_tokens != 0`) under their preceding aligned block digest (`chain[A/B - 1]`, or root `""` for `u < B`) in buckets sorted descending by `u` capped at 16 entries, with reverse lookup for O(log) cleanup when an entry leaves both RAM and disk (`retire_victim`, over-budget `publish_disk`, corruption removal) and on `clear()`. `lookup_longest` checks exact `N` first, then walks block index downward checking that bucket's `u` candidates (`lo < u < N`) before accepting aligned `lo`, verifying RAM candidates by exact tail bytes and disk candidates by exact chained `tail_digest` (and authenticating via CEPC file digest on load). Unit tests cover RAM and spill-tier exact `has_prediction` roundtrip, `300 → 410` unaligned hit at `300` (not `256`), no false hit when token `280` differs, aligned fallback on tail mismatch, sub-block root hits, 16-entry bucket bound, eviction and `clear`/`clear(false)` behavior, and `clear(false)` re-indexing after disk hit promotion.
- **`H1` decision:** Kept flat `PrefixSnapshot` with zero-copy immutable `shared_ptr` RAM leases (explicitly permitted flat option). Delta-backing global-layer prefix bytes would require materializing and allocating full 52-layer + draft snapshots on every RAM hit and spill write (breaking Track 1's zero-copy restore lease and adding restore latency), while local rings dominate per-snapshot footprint. No compaction latency or accounting regression introduced.
- **Text front-end:** `chat_template.cpp` tool-name lookup uses one pre-built `unordered_map<string_view, string_view>` preserving exact last-occurrence-wins semantics (including later-message occurrences, explicit `m.name` precedence, `tool_call_id` fallback, and empty last-name error parity). `tokenizer.cpp` adds a thread-safe `SegmentCache` (`shared_ptr` owned so `Tokenizer` stays copyable/movable, `mutex` + `list` LRU + transparent-hash `unordered_map`, max `512` entries, max `8 MiB` accounted bytes, skips `>64 KiB` segments, BPE computed outside the mutex). Tests verify cold-vs-warm bit-identity under LRU churn and `>64 KiB` segments, move survival, 8-thread concurrent `encode` bit-identity on synthetic and real 202k-vocab BPE (`test_tokenizer` real checkpoint HF parity **50/50** plus warm-cache and 8-thread checks pass), and duplicate-`tool_call_id` last-occurrence-wins parity against the legacy nested loop across 50 randomized histories.

### 4C · `S4` Decoupled Wide-Linear + Serial-Attention Short Prefill (`33 <= N < 512`) — **ENABLED & BIT-EXACT**

`GlimmerRunner::prefill_chunk` and `forward_tokens` (and `supports_decoupled_short_prefill()`) run QAT prompts in `33..512` rows (`512` cap per chunk in `engine_adapter` via `min(limit, 512)` which preserves scheduler's `256` dynamic cap while another slot decodes, and `boundary` cache checkpoints) with all four linear stages and `*_prefill` prequant seams over all `m` rows in one pass and explicit 32-row-sliced serial decode attention (`prepare_qk_and_store(..., prefill=false)` + `attend()` per `<=32`-row slice, advancing `s.end` cleanly; decoupled path plumbed via explicit `decoupled` flag so existing `prefill=false, m>32` callers like `forward_tokens` 1024-row chunks are 100% unchanged). `spec_prefill`/`cached_prefill` chunking stays serial/wide.

- **Bit-exactness on real INT4 QAT:** On all 4 domains (`math` 193, `coding` 156, `edit` 243, `prose` 171 tokens) decoupled prefill produces **`memcmp == 0` top-64 AND `logit_diff_elems = 0` (`max_diff = 0`) full FP32 logits** vs serial 32-row prefill on BOTH `q4_g64` and `bf16` KV, and identical `T=0` and `T=1` greedy/sampled token sequences. `test_runner_b70` adds S4 toggle/boundary/cursor parity checks and passes in both presets. `ce-verify --check-spec-parity` **18/18** pass; `ce-verify --check-prefix-parity` exits `0` (**112/112** cases exact).
- **Live `ce-verify --generate` S4 A/B** (`--max-tokens 128`): QAT coding prefill `prefill_tok_s` **`927.1 → 1543.5` (`1.66×`)** on `q4_g64` and **`912.4 → 1661.9` (`1.82×`)** on `bf16`, with exact `token_sha256` parity in both.

Receipt: [track4-short-ttft.json](track4-short-ttft.json) (HTTP `:18080`, `q4_g64` + suffix copy, greedy `max_tokens=64`):

| Prompt (`N` tokens) | Cold TTFT S4 OFF | Cold TTFT S4 ON | Cold S4 Speedup | Warm Exact 0-Pass TTFT | Warm `cached_tokens` | Cold/Warm Hash Parity |
|---|---:|---:|---:|---:|---:|---|
| `math` (`193`) | `257.1 ms` | **`144.7 ms`** | **`1.78×`** | **`3.17 ms`** (`~81×` vs S4-OFF cold) | `193` (all 5) | Exact |
| `coding` (`156`) | `181.5 ms` | **`98.7 ms`** | **`1.84×`** | **`3.14 ms`** (`~58×`) | `156` (all 5) | Exact |
| `edit` (`243`) | `288.7 ms` | **`135.2 ms`** | **`2.14×`** | **`5.78 ms`** (`~50×`) | `243` (all 5) | Exact |
| `prose` (`171`) | `211.8 ms` | **`101.4 ms`** | **`2.09×`** | **`2.90 ms`** (`~73×`) | `171` (all 5) | Exact |

Note: S4 OFF vs ON isolates S4 cold prefill (`4B` endpoint caching active in both). Multi-turn long (`A1 = 1,149` unaligned → `A2 = 1,351` tokens, exact token-prefix verified): `A2` warm multi-turn hits **`cached_tokens = 1,149`** (unaligned endpoint over aligned `1,024` block) with TTFT **`229.4 ms`** vs cold `A2` **`673.6 ms`** (**`2.94×`** TTFT speedup) and **exact `token_sha256` parity** (`A1` exact warm 0-pass TTFT `38.9 ms`, `cached = 1,149`, hash exact). Sub-block root-bucket unaligned (`B1 = 194` tokens `< 256` → `B2 = 215`): `B2` warm hits **`cached_tokens = 194`** at `46.5 ms` vs cold `144.1 ms` with **exact `token_sha256` parity**, and exact `B2` repeat hits `cached = 215` at `4.65 ms`.

### Track 4 HTTP Matrix & Hardware/Isolation Audit

Receipt: [track4-opt5-http.json](track4-opt5-http.json) (full unmodified `scripts/opt5-http.py` matrix via a port-`:8000`-tolerant `idle` wrapper on temporary `:18080` `ce-serve`, `q4_g64` + suffix copy, `--repeats 1`, so `ce-serve` on `:8000` was never unloaded/stopped):

| Workload | Track 3 | Track 4 |
|---|---:|---:|
| HTTP B1 Greedy (`W23`) | `168.25 tok/s` | `168.22 tok/s` |
| HTTP B2 Greedy (`W15`) | `189.69` | **`192.49` (`+1.48%`)** |
| HTTP B4 Greedy (`W7`) | `221.09` | `220.48` |
| HTTP B1 Sampled (`T=1`) | `129.81` | `129.91` |
| HTTP B2 Sampled (`T=1`) | `154.56` | **`155.44`** |
| HTTP B4 Sampled (`T=1`) | `179.98` | **`185.93` (`+3.31%`)** |
| Exact `token_sha256` vs Track 3 | — | **43/43 outputs (24/24 cases) bit-identical**, `opt5` exit `0` |
| Idle / standby / after-exit VRAM | `43,835,392 B` | **`43,835,392 B` (`0 B` delta)**; `ce-serve` `:8000` healthy and untouched |

Audit receipt: [track4-hardware-audit.json](track4-hardware-audit.json).

- **Builds & CTest:** `scripts/remote-b70.sh build release && build diagnostic && test release && test diagnostic` → **0 build warnings, 19/19 release + 19/19 diagnostic CTest pass on B70**; local host-only CTest **14/14 release** and **14/14 diagnostic** pass (fresh Unix Makefiles local diagnostic build dir). `test_tokenizer` with real `CE_TEST_TOKENIZER_JSON` passes HF 50/50 + warm/concurrency.
- **`.zebin` & spill:** **22/22 `.zebin` byte-identical** between `release` and `diagnostic` (GRF `128`/`256` as specified, SLM ≤ `128 KiB`, only `contract_spill` has nonzero spill). Per-kernel `.ze_info` on `dflash2` confirms all 37 kernels `0 B` spill.
- **Telemetry isolation & traces:** `nm -C` shows `0` `TapRecorder`/`LiveTap`/`Autobrane` symbols in release `libce_model.a`, `ce-serve`, and `ce-verify` (nonzero in diagnostic binaries as expected). `trace_production` stdout is byte-identical between `release` and `diagnostic` for serial default, speculative default (`FusedSpecRound` graph), and speculative with `CE_DFLASH_S1A=1` (includes `dflash_d1_cond_s1_round`/`merge` in captured graph), with diagnostic stderr `capture_capacity 0` (zero probe/telemetry allocations).
---

## Post-Audit Remediation · Astra Principal Audit (`post-track4-astra-synthesis.md`) — **PASS on B70**

Implemented **all 6 P1 fixes, all 6 P2 fixes and all 3 nits** from Astra's audit on top of the preserved uncommitted Track 0–4 state. Updated machine receipt: [track4-hardware-audit.json](track4-hardware-audit.json) (`post_audit_remediation` block). `ce-serve` on `:8000` (pid `1194977`) stayed untouched in zero-VRAM standby for every build and run (no HTTP unload/stop, `0` open `/dev/dri` fds, Sysman VRAM used `43,835,392 B` before and after all jobs, `0 B` delta; `xe-serve` absent).

### Fixes landed

- **P1.1 (sub-block RAM fingerprint isolation):** root unaligned bucket is `root_bucket_key(fp)` (BLAKE3 of fingerprint header with zero tokens), isolating each fingerprint's 16-entry bucket, plus explicit `snap.fingerprint == fp` check before any RAM tail comparison. Tests cover `194` (`m/serial`) queried with `520` (`m/dpas`) both directions, `has_drafter` flips, model/quant/KV/block_size changes across RAM and spill, `511/512` and `N-1` probes, quota isolation and reopen.
- **P1.2 (top-64 publication & validation):** `GlimmerRunner` sets `has_prediction` only for `PredictionOutput::Top64`; `Argmax` restoring a prediction hit returns `top[0]` with `top[1..63]` zeroed. `valid_prediction` enforces `0 <= token_id < 202048`, 64 unique IDs, finite `|value| <= 20` (no `±Inf`), NaNs only after all finite values, and strict `lm_head.cl` `key()` order (canonical `±0`, ascending `token_id` ties, NaNs lowest) on `insert` (`InvalidArgument`) and CEPC v2 `load` (`IntegrityError` → `corrupt_rejects` + unlink). Cross-mode `Argmax`/`Top64` RAM+CEPC GPU tests, 13 insert rejection cases and 7 valid-digest malformed CEPC controls pass.
- **P1.3 / P1.4 (concurrency & disk lifecycle):** `writer_mutex` serializes `admit` (insert + disk promotion), `spill_all`, `clear` and corrupt removal; RAM lookups take only `mutex` (strict `writer_mutex -> mutex` lock order). Temp files are fsynced then renamed under `writer_mutex` before publishing the new `disk` generation; all unlinks complete before `writer_mutex` is released. Monotonic `clear_epoch` and per-file `generation` re-checked before promotion or corrupt deletion; failed removals counted in `Stats::removal_failures`. `ram_bytes <= ram_budget_bytes` holds at every point. Pre-drain 1-slot budget and `spill_all`+`clear(true)` stress tests pass (also ThreadSanitizer-clean locally); `clear(false)` oversized disk-only unaligned limitation documented.
- **P1.5 (draft DPAS mask & non-finite):** fringe tiles (`t0 < first_min+16 && pos_s+15 > 2047`) compute per-lane `P·V` with explicit `(pk >= first_l && pk < right)` guard **before** reading `s_v`; interior tiles run BF16 XMX DPAS unconditionally (never diverges by lane/subgroup); active NaN scores propagate `NaN` into `peak`/`sum`/`acc`; `dflash_attn_dpas_merge` checks `w != 0 || isnan(w)`.
- **P1.6 (5-Gate coverage):**
  - `test_dflash2_b70`: independent FP64 oracle + Gate 1 class parity over 50 configs (masked `NaN`/`±Inf` V at `2047/2048/2079/2080`, leading/interior live NaN K scores then finite tiles, `±0`, empty splits up to `splits=128`, heterogeneous pairs incl. `(156,2048)`), Gate 3 FP64 oracle + `EdgeShapes`, Gate 4 on `splitkv`/`_round` part `acc` and `2^20`-term `merge` accumulation, real-kernel planted controls; stacked S8 `qkv`/`commit_kv`/`gate_up` (widths `6144`/`10240`/`39936`, `k=6656`) 5 gates + full-column slice equivalence; `dflash_copy_bf16` bitwise + single-list chain order + non-aliasing; `dflash_rope_commit_all5_round` `keep`/`pos` wrap, exact sentinel non-aliasing, non-finite classes and bitwise parity vs non-round.
  - `test_seams_b70`: row-2 cancellation terms now go to actual `up` (`gbuf + F` on stacked `2F` pitch, stride `pitch`) with `rs == 64` per-group check; both `swiglu_qat_prequant_prefill` and `attn_gate_qat_prequant_prefill` (stacked and planar pitches) run `gate4_accumulation` (`2^20` terms) + device dropped-unit and BF16 accumulator controls.
  - `test_attn_b70`: `G6` (`gqa_attn_decode_splitkv_g64_coop`) and `N2` (`gqa_attn_swa_fused_slm`, `M=32`) forced directly through `2^20`-term FP32 cancellation + device dropped-unit and BF16 controls.
  - `test_runner_b70`: 52-layer synthetic QAT model (borrowed layer-0 tensors) in `bf16` and `q4_g64` covering `194→300`, `256→511`, `511/512` (`511→512`, `510→512`, `511→513`) and SWA ring wrap (`2064→2112`, `2079→2112`) in RAM and CEPC spill verifying `matched_prefix_tokens`, full FP32 logits, top-64, all 52 KV layers and next decode; plus manual restore + S4 nonpredicting Layer-51 `kv_only` chunks + draft rings + draft-committed next decode.
- **P2.1–P2.6 & nits:** `P2.1` duplicate `context_id` rejected pre-enqueue in `propose_batch`/`commit_batch` (cursors, ring bytes, launches/submissions unchanged). `P2.2` `GraphKey` includes `DFlash2Drafter*` and `s1a` (off/on/off and multi-drafter instances tested). `P2.3` `lookup` retries `N-1` on predictionless full-`N` hit for bounded sampling and `step_prefill_chunk` saves/stops at `boundary`/`last` (`N-1`) via `src/serve/prefix_policy.hpp` with accurate `draft_earliest` and complete `N` prediction preserved (`N ∈ {1, 156, 256, 257, 1351}` tested: full-logit repeat computes `1` remaining row). `P2.4` `DraftDebugSnapshot` `proj_rows`/`proj_off` with `proj_rows`-only rebuild and `d - proj_off` remap in `debug_score_candidates` (dot before raw logit) and `profile_track0` (verified against device scores per depth and real exits tallies `sum_cats == rounds`). `P2.5` profiler captures launch `sliding`/`bytes` (decode arg 5/4, prefill 7/6, merge bytes 4, `kv_store_only` sliding 6/bytes 5, 0-based indices; G6 `g64_coop` global, N2 `swa_fused_slm` SWA) instead of modulo-52, counts/fails `zeEventQueryKernelTimestamp` errors and computes `avg_board_w` from `(energy_end_uj - energy_start_uj)/elapsed_us`. `P2.6` `FusedSpecRound::run` entry enforces `supports()`, `remaining > 0`, `top_k <= top_count` (`T>0`) and `Top64`/greedy-`Argmax` before any device submission. Nits: N6 SLM union `aligned(32)`, `dflash2.hpp` flush comments (`1`/`2` proposal flushes, `B+3` stacked commit flushes), `SegmentCache` accounted-payload comment.

### Verified receipts

| Check | Result |
|---|---|
| Local fresh release / diagnostic CTest | **14/14 release + 14/14 diagnostic pass**, **0 build warnings** (fresh `/tmp/ce-final-rel`, `/tmp/ce-final-diag`, Unix Makefiles, clang++) |
| B70 clean rebuild (`scripts/remote-b70.sh`) | After `cmake --build --preset ... --target clean` on both presets: `build release` and `build diagnostic` rc `0`, **0 warnings both** |
| B70 CTest release / diagnostic | **19/19 release + 19/19 diagnostic pass** (`100%`, exit `0`) |
| `.zebin` release vs diagnostic | **22/22 byte-identical** (extracted `.zebin` SHA-256 verified against header digest) |
| `.ze_info` spill / SLM / GRF | Only planted `contract_spill` (`5,056 B`); **all other 21 modules `0 B` spill**; `dflash2` **37/37 kernels `0 B` spill**, GRF `256`, max SLM `24,576 B` (DPAS attention kernels `0 B` spill, SLM `24,576 B`, GRF `256`); `gqa_attn_prefill` SLM `65,536 B` spill `0` GRF `256` |
| Release `nm -C` telemetry symbols | **`0`** `TapRecorder`/`LiveTap`/`Autobrane` in release `ce-serve`, `ce-verify`, `libce_model.a` |
| `trace_production` release vs diagnostic | **3/3 byte-identical**, identical to pre-audit hashes (`serial_default` `f5e48d953d4fbd00…` `2969` launches, `spec_default` `2ef7423bb37b16f8…` `5104` launches, `spec_s1a_on` `91d4d5effcea6659…` `5106` launches), diagnostic stderr `capture_capacity 0` |
| `ce-verify` parity | `--check-spec-parity` **18/18** exit `0` (also **18/18** with `CE_DFLASH_S1A=1`); `--check-prefix-parity` **112/112** exit `0` |
| Live smoke & tokenizer | `test_dflash2_b70 <models_root> DBlaze-P8` pass S1-A OFF and ON (`propose` == `propose_batch`, `first=584`); real HF tokenizer parity **50/50** |
| `pos=2048` draft DPAS latency (`--mode kernels --kv q4_g64`) | `dflash_attn_dpas_splitkv` **`0.3645 ms`**, `merge` **`0.0262 ms`**, attention sum **`0.3906 ms`** (within `0.35–0.40 ms` target; Track 3 pre-audit reference `0.3234 + 0.0321 = 0.3555 ms`; `propose` GPU `5.250 ms` / wall `6.464 ms` vs pre-audit `5.202`/`6.398` ms) |
| Global/SWA attribution (3 iterations at `pos=2048`) | `M=1`: SWA decode `117` + SWA merge `117` (`39` layers × 3), G6 `g64_coop_global` `39` + global merge `39` (`13` layers × 3); `M=32` (N2): `swa_fused_slm_swa` `117` (`0` SWA merges), G6 global `39` + global merge `39`. `timestamp_query_errors = 0`, `untimed = 0`, `overflow = 0`; `avg_board_w = 204.41 W` over `18.32 s` (`gpu_mhz=2800`, `pkg=56°C`, `vram=56°C`) |
| Production decode receipt (`--kv q4_g64`) | Serial pooled/median **`36.52` / `36.60` tok/s**; spec W23 pooled/median **`136.17` / `102.94` tok/s**; **identical `token_sha256`** `3fdafbd6916d7dffe2560aebdd520ecf7fe272e2e7f52fde2d99a06273014128` (`gpu_mhz=2800`/`2800`, `power_w=181.5`/`206.0`, `temp_c=46`/`47`) |
| Standby / hygiene | `ce-serve` pid `1194977` before and after, `0` `/dev/dri` fds while idle, Sysman VRAM `43,835,392 B` before and after all jobs + live smokes (`0 B` delta), `:8000` listening, `xe-serve` absent |

### Post-Audit Final Closure (All 6 P1s, 6 P2s & 3 Nits Closed, Verified on B70)

Following `codex/gpt-6.3-astra` (`xhigh`) audit + re-check, 3 parallel `pi/opencode-go/kimi-k3.2-flash` (`max`) workers closed all remaining P1/P2 items with disjoint file ownership:
- **P1 Secondary-Index Leak & P1.4 Rename Failure (`prefix_cache.cpp`):** Unspilled RAM victims are evicted from both `secondary` buckets and `secondary_parent` immediately; victim `rename()` failures trigger all-or-nothing rollback returning `IoError` without losing the victim; predictionless boundary saves preserve existing `has_prediction == true` entries across RAM and disk tiers (verified with planted red controls + `5,000`-prefix ghost test + `EISDIR` rollback test).
- **P1.5 Active `-Inf` Fringe & P1.6 Per-Entry Gate Matrix (`dflash2.cl`, `test_dflash2_b70.cpp`, `test_runner_b70.cpp`):** Active `-Inf` fringe and interior tiles propagate `NaN` identically to the FP64 oracle (`0` mismatches in `632,832` host fuzz checks + B70 `pos=2048` row 15 key 16 `-Inf`/NaN V test on plain/`_round`/`_pair`); added `_pair` Gate 4 cancellation, stacked S8 `_1/_2/_4` Gate 1 + Gate 4 coverage, and exact `62 + 44` (`194 → 256 → 300`) 52-layer S4 checkpoint sequence.
- **P2.4/P2.5 Diagnostic Profiler (`dflash2.cpp` `#if CE_ENABLE_TELEMETRY`, `profile_track0.cpp`):** Device-order SIMD16 pairwise reduction in `debug_score_candidates`, separated raw unary vs S1-A depth-1 vs all-depth oracle shortlist tallies, packed `propose_batch`/`commit_batch` in `mode_batch`, and strict `window_valid` enforcement (non-zero exit on overflow/untimed/timestamp errors).
- **Final B70 Verification (`2026-12-24`):** `19/19` release + `19/19` diagnostic B70 CTests (`0` warnings), `14/14` local release + diagnostic (`0` warnings), `22/22` byte-identical `.zebin`, `0 B` spill on all non-planted modules, `0` release telemetry symbols, `3/3` byte-identical `trace_production` (`capture_capacity 0`), `18/18` `--check-spec-parity`, `112/112` `--check-prefix-parity`, `pos=2048` draft DPAS `0.3648 + 0.0270 = 0.3918 ms`, and packed `mode_batch` (`window_valid: true`) down from `43.93 / 57.21 / 75.48 ms` (Track 0) to **`41.24 / 47.78 / 54.25 ms`** (`B=4` `propose`: `29.68 → 12.07 ms`, `commit`: `5.18 → 2.44 ms`, `pooled = 515.25 tok/s`). Full kernel-by-gate matrix recorded in [track4-hardware-audit.json](track4-hardware-audit.json); packed receipts saved in [track4-post-audit-kernels.json](track4-post-audit-kernels.json) and [track4-post-audit-batch.json](track4-post-audit-batch.json).
