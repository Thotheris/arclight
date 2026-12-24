# Arclight · Phase 6 · Live serving on Intel Arc Pro B70

On 22 December 2026, the release server passed all nine routes and returned to **0 B above idle** on unload. Repeating a 16,384-token prompt reduced time to first text from **12,922 ms to 199 ms** (64.9×). Both responses had the same token hash.

The [JSON receipt](p6-final-serve.json) contains the commands, prompt text, token hashes, sensors, build checks and full metrics. Tests used `compute-b70` on loopback port 18080. The system server stayed off. At exit, both ports were closed, the GPU had no render clients and Sysman read 43,835,392 B.

## HTTP performance

Meta INT4 QAT, DBlaze-P8, W23 best-first at tree temperature 1.4, Q4_g64 global KV, suffix copy and a 6 GiB RAM prefix cache. The client used the [Phase 4 prompts](p4-speculative.json) and undated low-effort chat template over raw completion SSE. Each response stopped at EOS or 256 IDs. Both runs used seed 42, top-k 64 and top-p 0.95.

| Target T | Cache | Pooled decode tok/s | Median tok/s | Median TTFT ms | E2E tok/s | τ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Cold | 145.68 | 210.42 | 267.8 | 120.10 | 6.85 |
| 0 | Warm | 145.42 | 210.46 | 36.0 | 142.07 | 6.85 |
| 1 | Cold | 112.87 | 159.50 | 272.6 | 96.41 | 5.29 |
| 1 | Warm | 112.86 | 159.87 | 38.4 | 110.82 | 5.29 |

Two fresh server runs reversed temperature order. Each prompt had one miss and one hit per temperature. All eight distinct outputs matched their serial Q4_g64 token hashes on both passes. Cold and warm describe the prompt cache with weights already loaded. These four-prompt medians are descriptive.

TTFT starts before the HTTP connection and ends on the first nonempty text delta. Decode excludes the first ID and ends at `[DONE]`. Pooled rates divide total IDs by total time. E2E includes TTFT and the first ID. τ counts decoded IDs per committed round.

| Cold prompt | Greedy tok/s | TTFT ms | T=1 tok/s | TTFT ms |
|---|---:|---:|---:|---:|
| Math | 197.11 | 271.2 | 167.84 | 281.0 |
| C++ | 281.61 | 230.8 | 151.16 | 232.0 |
| JSON edit | 223.73 | 348.6 | 201.10 | 354.1 |
| Prose | 87.49 | 264.3 | 69.66 | 264.1 |

Across all 16 short-prompt requests, mean GPU clocks ranged from 2746 to 2800 MHz. Board power averaged 196.7–203.6 W per request. Package and VRAM temperatures peaked at 56 and 58 °C. The separate 16K test restored 16,383 tokens and recomputed the final position. Peak device use there was 18.75 GB.

### Reference results

| One B70, W23 | Greedy tok/s | Greedy τ | T=1 tok/s | T=1 τ |
|---|---:|---:|---:|---:|
| Phase 6 HTTP decode, cold prompts | 145.68 | 6.85 | 112.87 | 5.29 |
| Phase 4 raw decode, copy on | 144.77 | 6.78 | 135.89 | 6.39 |
| Phase 4 raw decode, copy off | 144.29 | 6.78 | 135.46 | 6.39 |
| Published B-Line HTTP E2E | 196.80 | 7.82 | 165.40 | 6.58 |

[Phase 4](p4-speculative.md) used BF16 KV. Different continuations change acceptance and throughput, so these rates cannot isolate HTTP overhead. The [DBlaze-P8 model card](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8/blob/ff85d86097ee20a480f9c28984e6dc101acdf048/README.md) reports B-Line v1.4.0-rc2 on 20 GSM8K prompts with INT8 KV, copy off and a 600-token cap. Its end-to-end rate includes prefill.

## API and standby

- Health, models and decisions agreed on loaded state. OpenAI chat passed JSON and SSE, reasoning effort, dynamic temperature and a structured `get_weather` call for Paris. Raw completions passed SSE, seeded parity and cross-token stops. A zero dynamic temperature cap reproduced greedy IDs.
- Anthropic messages returned the same weather arguments as `tool_use`. The SSE stream delivered thinking and text blocks through `message_stop`. The count endpoint agreed with input usage at 161 tokens.
- Independent Sysman readings in bytes went from **43,835,392 idle** to **18,704,117,760 loaded**, back to **43,835,392 unloaded**, then **18,048,016,384 reloaded** before generation. Standby inference returned 503. Reload returned 200 and reproduced “Paris”. SIGTERM shut down the release process cleanly.
- Diagnostic serving with EXL3 5.0 and Q4_gs32 restored a disk-only prefix and streamed 16 ITOK and 64 ITAP frames across two requests. Live taps use serial decode so each record describes a committed token.

## Production isolation and stalled viewer

Local Unix Makefiles passed **14/14** in each preset. Clean Ninja builds on B70 passed **19/19** each without compiler warnings. All **21/21** embedded ELF hashes matched. The deliberate spill control recorded 5,056 B and every other binary reported 0 B. The EXL3 production traces matched byte for byte across 14,283 launches and 32 tokens. Both release executables had zero TapRecorder, LiveTap or Autobrane symbols.

The copy-only queue at group 1 transferred BF16 residuals into pinned slots. The verifier checked 32 ITOK and 128 ITAP headers and matched all 851,968 finite values against verification captures. The nonreading viewer induced 301 socket drops and zero DMA errors. Production and live sampling produced identical IDs at **34.761 and 34.759 tok/s**. No socket wait ran on decode. Wall time differed by **+0.106 ms over 64 steps**.

## Frozen BF16 concept comparison

Each concept followed its own ancestor-masked path. We took the final prompt position after the MLP residual, saved the 16-concept bank, and verified its BLAKE3 digest on reload. Both candidates used the same bank and BF16 KV without fitting rotations. Δ measures changes in pairwise cosine across 120 pairs. Neighbor overlap uses k=3 out of 15 possible neighbors.

| Candidate | Block | Mean abs Δ | RMS Δ | mNN@3 | Centered CKA | BF16 rank | Candidate rank | Mean cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INT4 QAT | 14 | 0.00345 | 0.00445 | 0.9583 | 0.99967 | 14.581 | 14.598 | 0.99029 |
| INT4 QAT | 15 | 0.00435 | 0.00534 | 0.9167 | 0.99964 | 14.587 | 14.602 | 0.99066 |
| INT4 QAT | 19 | 0.01629 | 0.01790 | 0.9583 | 0.99920 | 14.536 | 14.563 | 0.98946 |
| INT4 QAT | 51 | 0.02412 | 0.02775 | 0.9375 | 0.99291 | 14.258 | 14.360 | 0.97185 |
| EXL3 5.0 | 14 | 0.00110 | 0.00135 | 0.9792 | 0.99998 | 14.581 | 14.580 | 0.99932 |
| EXL3 5.0 | 15 | 0.00132 | 0.00158 | 1.0000 | 0.99998 | 14.587 | 14.586 | 0.99934 |
| EXL3 5.0 | 19 | 0.00183 | 0.00230 | 1.0000 | 0.99995 | 14.536 | 14.534 | 0.99931 |
| EXL3 5.0 | 51 | 0.00193 | 0.00235 | 1.0000 | 0.99983 | 14.258 | 14.265 | 0.99907 |

All layers had zero non-finite values. EXL3 retained higher mean cosine and centered CKA at every measured block. The largest gap appeared at block 51. This small panel measures residual geometry only.
