# Combined Opt-1, Opt-2, Opt-4 and Opt-5 on the Arc Pro B70

Measured on `compute-b70` on 22 December 2026 Pacific time at `cecbc46`. The [JSON receipt](combined-opt1245.json) contains the individual timings, clocks, power, temperatures, output hashes, build evidence and service checks.

## Prefill and plain decode

The release build used BF16 KV. The reference rates come from [Phase 4 prefill](p4-speculative.json) and [Phase 4 plain decode](p4-qat-vs-exl3-shootout.json). Both next-ID hashes and both 32-ID continuations matched the archived runs.

| Workload | Phase 4 tok/s | Pooled tok/s | Median tok/s | Change |
|---|---:|---:|---:|---:|
| QAT prefill 4,096 | 1777.78 | 1978.07 | 1978.07 | +11.27% |
| QAT prefill 16,384 | 1379.06 | 1508.30 | 1508.30 | +9.37% |
| QAT decode | 34.69 | 36.79 | 36.79 | +6.06% |
| EXL3 5.0 decode | 22.39 | 23.44 | 23.44 | +4.70% |

Prefill used cyclic repetitions of the coding chat and one equal-length warmup. Each length has one timed pass. Plain decode used eight warmup steps, a reset and 31 timed steps after the first output.

## DBlaze-P8 with QAT and BF16 KV

Each of the four prompts ran with a nine-ID warmup and up to 256 generated IDs, including EOS. Pooled throughput excludes the first output and divides total decoded IDs by summed decode time. The median is over four per-prompt step medians. Changes use the same settings in the archived [Phase 4 suite](p4-speculative.md).

| Mode | T | Copy | Phase 4 tok/s | Pooled tok/s | Median tok/s | Change | IDs/step | ms/step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Serial | 0 | Off | 34.48 | 36.57 | 36.50 | +6.05% | 1.00 | 27.34 |
| W23 BestFirstTemp | 0 | Off | 144.29 | 156.41 | 202.84 | +8.39% | 6.78 | 43.35 |
| W23 BestFirstTemp | 0 | On | 144.77 | 156.70 | 202.93 | +8.24% | 6.78 | 43.27 |
| Serial | 1 | Off | 34.48 | 36.57 | 36.50 | +6.05% | 1.00 | 27.35 |
| W23 BestFirstTemp | 1 | Off | 135.46 | 146.65 | 193.77 | +8.27% | 6.39 | 43.57 |
| W23 BestFirstTemp | 1 | On | 135.89 | 146.99 | 174.57 | +8.17% | 6.39 | 43.47 |
| W23 ZE | 1 | Off | 133.16 | 144.29 | 167.31 | +8.35% | 6.29 | 43.62 |
| W23 ZE | 1 | On | 132.70 | 143.84 | 161.94 | +8.39% | 6.25 | 43.43 |

All 24 W23 runs matched live serial and archived serial hashes across math, coding, edit and prose. The separate 64-ID coding check passed all 36 comparisons across QAT and EXL3 5.0, widths 7, 15 and 23, and both suffix settings. Sampled comparisons used seed 42, top-k 64 and top-p 0.95. The tree temperature was 1.4. These tests cover the sampled streams at this seed.

## HTTP with Q4 G64 KV and suffix copy

The four-slot scheduler used 512-token prefill chunks and a 262,144-token limit per slot. Each group ran once. Rates count decoded IDs from first text delta to final SSE completion, including tails as clients finish. The B=1 control ran the same build with one slot.

| Mode | Clients | Pooled tok/s | Median tok/s | One-slot control tok/s | B=1 change |
|---|---:|---:|---:|---:|---:|
| Serial greedy | 1 | 36.43 | 36.42 | 36.43 | -0.01% |
| Serial greedy | 2 | 53.82 | 54.02 | — | — |
| Serial greedy | 4 | 90.25 | 90.25 | — | — |
| Greedy W23 | 1 | 156.96 | 225.99 | 157.08 | -0.07% |
| Greedy W15 | 2 | 173.28 | 203.61 | — | — |
| Greedy W7 | 4 | 185.94 | 185.94 | — | — |
| T=1 W23 | 1 | 121.51 | 171.88 | 121.78 | -0.22% |
| T=1 W15 | 2 | 139.59 | 164.10 | — | — |
| T=1 W7 | 4 | 150.36 | 150.36 | — | — |

The four-slot configuration stayed within 0.23% of the single-slot control at B=1. Each configuration ran once, so small differences may reflect run-to-run variation. Both concurrent settings improved aggregate throughput, but fell short of the [Opt-5 targets](../plans/opt-5-continuous-batching.md) of 180 tok/s at B=2 and 200 tok/s at B=4.

All 42 completed sessions in the four-slot matrix matched their reference hashes. The four standard domains also matched the [Phase 6 HTTP receipt](p6-final-serve.json). The cold 16,384-token prompt overlapped coding decode. The coding stream had a maximum gap of **367.77 ms** and p99 of 363.88 ms between nonempty text deltas.

Cancelling one stream released its slot within 33.10 ms. All three siblings finished correctly. Unload drained the active stream and returned to 43,835,392 device bytes, **0 B above idle**. Reload reproduced the math hash.

## Build and deployment

- Both Unix Makefiles builds passed 14/14 local tests. Both B70 builds passed 19/19. All four passed the standalone serving API test with zero compiler warnings.
- Both production audits matched the release and diagnostic dispatch traces. All 22 embedded zebins matched byte for byte and by SHA-256. Release binaries contained zero audited telemetry symbols. Only the planted spill control spilled registers.
- The 512-row release trace recorded 208 coalesced input quantizations and 208 QAT GEMMs. Both builds selected B1a with interleave and prefetch. QAT GEMM used 256 GRF. Glimmer seams used 128 GRF and 224 B SLM. The speculative round used 128 GRF.
- Serial decode and the target inside the captured speculative graph each recorded 577 launches, including 209 fused prequants. The graph used one verification workgroup and 52 KV compaction workgroups.
- The user service runs the audited release executable on 0.0.0.0 port 8000. Health and decisions reported a loaded INT4 target, DBlaze-P8, Q4 G64 KV and width 23.

## Reproduction

With the service stopped and GPU idle, build and test both presets with `scripts/remote-b70.sh`. Run `scripts/p6-audit.py` with the INT4 directory, first alone and then with `--drafter` pointing at DBlaze-P8. For the wide trace, resize the tokenized input of a temporary copy of `trace_production.cpp` to 512 IDs using its first ID as padding, then link against the same release libraries.

Use `ce-verify --generate` with `--warmup` and the coding prompt, setting `--max-tokens 1 --prefill-tokens N` or `--max-tokens 32`. Run `--check-spec-parity` on both checkpoints with 64 tokens. Feed `--bench-spec` the ordered trials from the JSON as width, temperature, ZE flag, suffix flag and prompt on each line, with `--warmup --max-tokens 256 --tree-temp 1.4`. Use `python3 scripts/opt5-http.py --max-concurrent 4 --repeats 1` and repeat with one slot.
