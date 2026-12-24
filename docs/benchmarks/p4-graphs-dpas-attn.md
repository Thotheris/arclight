# Arclight · Phase 4.1 and 4.3a on the Arc Pro B70

Measured on `compute-b70` on 2026-12-22 with BF16 KV. The [JSON receipt](p4-graphs-dpas-attn.json) includes per-run GPU MHz, board power, temperature, token hashes and module hashes.

## Decode

| EXL3 | Direct full logits | Direct top-64 | Replay top-64 | Full to replay | Top-64 to replay |
|---|---:|---:|---:|---:|---:|
| 4.0 bpw | 21.23 | 21.41 | 22.43 | 1.057× | 1.047× |
| 5.0 bpw | 21.23 | 21.31 | 22.38 | 1.054× | 1.050× |

Rates are pooled tokens/s over 31 timed decode calls after warmup. The first of 32 generated IDs comes from prefill. All six runs matched the [Phase 3 coding prompt](p3-quality-shootout.md) SHA-256 `1f2da547049f5ef31a1ff75c6c9115260d6d000023a073970345aa8d739fbfd1`. This is one prompt and one measured generation per mode.

Direct submission rebuilds one in-order list per step. The previous runner already computed top-64 on device. Full-logit scoring adds 808,192 bytes per row. Replaying the list saves roughly 2 ms per token with top-64 held constant. The Phase 0 launch microbenchmark measured a different workload.

A graph captures the 208-byte input copy, embedding, all layers, LM head, softcap, ranking and 512-byte output copy per row. Argmax transfers 8 bytes per row. Validated tree parents expand to ancestor masks on device. The same recording serves linear and tree verification for each row count and split bucket. KV growth and scratch replacement invalidate captured pointers. A new recording is then required. Explicit full logits use a separate softcap and copy after replay.

## Prefill

| 4,096 tokens | Phase 3 FP32, ms | BF16 DPAS, ms | Speedup |
|---|---:|---:|---:|
| Local SWA | 33.080 | 6.841 | 4.836× |
| Global NoPE | 45.874 | 9.169 | 5.003× |

Each median covers 11 warmed single-layer replays including QK preparation, KV writes, attention and local ring publication where applicable. The FP32 baseline was rerun before editing. End-to-end prefill measured **1,334.4 tokens/s at 4.0 bpw** and **1,317.9 tokens/s at 5.0 bpw**. Each timing covers one warmed prefill of the rendered coding prompt repeated to 4,096 IDs in four 1,024-row chunks, including the last-row prediction.

Each SIMD16 lane owns a query head. The subgroup reuses one packed K/V tile across the 16 heads. Online maxima, denominators and accumulators stay FP32. DPAS rounds Q, decompressed K/V and numerator weights to BF16. Absolute tile boundaries preserve bitwise chunk parity, including a one-row tail. FP32 serial decode uses different rounding. The attention contract models DPAS rounding in an independent FP64 oracle and checks FP32 serial verification separately. The runner retains the short-prompt path below 512 rows and for unsupported wide linear projections.

## Verification

Both presets passed 9/9 local host tests (Unix Makefiles, no local `ocloc`) and 14/14 live B70 tests with zero compiler warnings. The graph fixture checks both backends with EXL3 and synthetic QAT weights, including M = 1, 16, 24, 32, tree commit, SWA wrap and KV growth. It intercepts launch and copy appends to detect unexpected re-recording and transfers.

All 20 embedded zebins matched byte for byte across presets. All production kernels reported 0 B spill. The planted spill control reported a nonzero spill. The EXL3 4.0 production dispatch and allocation traces matched across presets, and diagnostic capture capacity stayed at zero. Attention uses 256 GRF, 8 KiB SLM and 0 B spill. Disassembly showed 18 static SIMD16 `dpas.8x8` instructions with BF16 inputs and FP32 destinations in the prefill kernel. The five gates include a 1,048,576-key cancellation case for both decode and DPAS. Across tested formats, chunked DPAS outputs were byte-identical to single-shot DPAS. The largest relative L2 difference against FP32 serial attention was 0.00436.

## Reproduce

Build both presets on the B70 with `ocloc`, check for contention and run `ctest --preset release -V` and `ctest --preset diagnostic -V`. The attention test emits the per-layer timings. For each EXL3 checkpoint set `model` to its directory and run the following commands from the project root.

```bash
args=(--generate "$model" --warmup --prompt 'Write a concise C++20 function to check if a number is prime.')
build/release/ce-verify "${args[@]}" --max-tokens 32 --no-graph --full-logits
build/release/ce-verify "${args[@]}" --max-tokens 32 --no-graph
build/release/ce-verify "${args[@]}" --max-tokens 32
build/release/ce-verify "${args[@]}" --max-tokens 1 --prefill-tokens 4096
```
