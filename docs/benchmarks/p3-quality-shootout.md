# Arclight · Phase 3.4 · Muse Glimmer 1.5 30B on the Arc Pro B70

Measured on `compute-b70` on 2026-12-22.

**EXL3 5.0 reproduced all 128 BF16 greedy IDs at 21.02 tokens/s.** On this four-prompt panel it reduced mean KL by 70% relative to 4.0 while giving up 0.6% in pooled rate. EXL3 6.0 had the lowest KL and the highest top-five overlap. Its pooled decode rate was 24% below 5.0. The panel is small and includes predictable chat framing.

## Weight precision with BF16 KV

| Weights | KL mean / median | Mean ΔNLL | Top-1 | Top-5 | Exact 32 IDs | Pooled / median tok/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 streamed | 0 / 0 | 0 | 100% | 100% | reference | 0.59 / 0.60 | 29.36 |
| EXL3 4.0 | 0.005322 / 0.004679 | +0.001866 | 99.22% | 89.84% | 3/4 | 21.16 / 21.20 | 16.85 |
| EXL3 5.0 | 0.001578 / 0.001443 | +0.000624 | 100% | 93.59% | 4/4 | 21.02 / 21.07 | 19.85 |
| EXL3 6.0 | 0.000537 / 0.000556 | +0.001109 | 100% | 95.16% | 4/4 | 15.96 / 15.99 | 22.85 |

The only weight-panel mismatch began at index 21 of the prose continuation with EXL3 4.0. Median rate above is the median of the four per-prompt median decode rates. All four runs reported a median of 2,800 MHz. Median board power and package temperature were 92.9 W and 53.5 °C for BF16, 225.8 W and 60.5 °C for 4.0, 250.6 W and 57.5 °C for 5.0, and 231.3 W and 61.0 °C for 6.0.

## Global KV precision with fixed EXL3 5.0 weights

All eight next-token retrieval checks recovered the exact word. INT8 had the lowest divergence of the compressed caches. Rotated Q4_g64 saved 6,815,744 bytes at 16K compared with Q4_gs32 and had lower KL on the panel and both retrieval predictions.

| Global KV | Panel mean KL | Top-1 | Exact 32 IDs | Retrieval KL at 4K / 16K | 16K median ms | KV bytes at 4K / 16K |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 128/128 | reference | 0 / 0 | 50.64 | 137,592,832 / 301,170,688 |
| INT8 | 0.000532 | 127/128 | 3/4 | 0.000407 / 0.000409 | 50.76 | 112,033,792 / 198,934,528 |
| Rotated Q4_g64 | 0.004951 | 126/128 | 2/4 | 0.000938 / 0.000750 | 50.76 | 98,402,304 / 144,408,576 |
| Meta Q4_gs32 | 0.005992 | 125/128 | 1/4 | 0.001117 / 0.004474 | 50.83 | 100,106,240 / 151,224,320 |

The table reports allocated buffers at the end of prefill. All formats used 83,066,880 bytes for local rings. At 16K, the global buffers alone were 218,103,808 bytes for BF16, 115,867,648 for INT8, 61,341,696 for rotated Q4_g64 and 68,157,440 for Q4_gs32.

## Production audit

**Pass on the measured EXL3 4.0 workload.** All 20 embedded zebins matched across presets. The audit reconstructed the bytes from generated headers and verified each SHA-256 against its embedded value. Only the planted `contract_spill` negative control had nonzero spill (5,056 bytes). All other modules reported 0 B spill. The release executable contained no shootout, ABC replay or capture accessor symbols.

A separate test executable recorded Level Zero kernel names, grid dimensions, group sizes, event counts and allocations. The two traces matched byte for byte over 75,051 launches including weight preparation. Of those, 73,272 launches covered prefill and 31 decode steps. Both presets made zero Level Zero allocations from the start of prefill through the last token. Diagnostic Production's capture vector had zero capacity.

Each untraced pass warmed up on the coding prompt and eight decode steps, reset the runner, then generated 32 IDs. The order was release then diagnostic, repeated three times.

| Build | Pass 1 tok/s | Pass 2 tok/s | Pass 3 tok/s | Pooled tok/s |
|---|---:|---:|---:|---:|
| Release | 21.300 | 21.272 | 21.329 | 21.300 |
| Diagnostic Production | 21.295 | 21.293 | 21.294 | 21.294 |

The diagnostic rate was 0.029% lower, within the observed release variation. All six passes and both traces produced SHA-256 `1f2da547049f5ef31a1ff75c6c9115260d6d000023a073970345aa8d739fbfd1`.

Both builds passed 9/9 local tests and 13/13 B70 tests without compiler warnings. The local host lacked Ninja and `ocloc`, so the local presets used Unix Makefiles and the CPU fixtures. The B70 ran the full GPU suite with Ninja and `ocloc`.

## What the measurements cover

- The [JSON receipt](p3-quality-shootout.json) records the four user prompts, rendered chats, hashes, per-prompt measurements, means and medians. Each checkpoint had the same tokenizer SHA-256. The template uses low reasoning strength, omits the date and includes the assistant generation prompt. The tool case registers a weather function with a required city parameter.
- For each prompt, the reference generated 32 greedy tokens. Candidates scored those **same prefixes**, including after a greedy divergence. KL uses all 202,048 softcapped logits in nats. ΔNLL is candidate minus reference on the reference argmax. Top-5 is the intersection size divided by five. Independent fixed-length greedy runs supply the output hashes and first differing index (zero-based). Chat framing counts toward 32 tokens. These metrics measure agreement with the reference. They do not assess task accuracy or completed tool calls.
- The weight reference reads the original BF16 tensors layer by layer. Its diagnostic-only cache retains up to 29 GiB of whole matrices, streaming the remainder through 16 MiB staging buffers. Rate measurements exclude loading and prefill. They include 31 decode steps with full-logit readback. The JSON gives median live clock, board power and package temperature per prompt. Peak VRAM is the highest sampled device-wide Sysman usage during decode, including driver allocations.
- The retrieval cases use a repeated tide-gauge field note. The secret word appears once, at token 876 or 3,090. The assistant prefix ends in “The secret word for the Aurora archive is”. Success requires the next greedy token to equal ` silver` (ID 27010). The answer is beyond direct local attention in both cases. This checks one prompted recall per length and format. It cannot establish which layers carried the information or predict 128K performance.
- KV bytes count the 39 local BF16 rings (2,048 positions plus 32 spare slots each) and the 13 global buffers. The receipt separates live payload, allocated capacity at prefill and capacity after the first decode doubles the global buffers. Attention scratch and driver alignment are excluded. The latency median covers 31 decode calls after prefill, including the first growth step.

## Reproduce on the B70

Build both presets with `ocloc` and confirm the GPU is free. From the repository root, choose a new run directory with space for about 1 GiB of reference and candidate files.

```bash
for preset in release diagnostic; do
    cmake --preset "$preset"
    cmake --build --preset "$preset" -j8
done
scripts/p3-shootout.sh ~/llm/models/muse-glimmer /tmp/p3-run
```

The script writes `/tmp/p3-run/receipt.json`. Python's standard library validates and aggregates the files offline. All model execution and scoring use C++ and Level Zero. The binary intermediates contain the ASCII prompt digest followed by 32 records of a uint32 greedy token and 202,048 float32 logits in little-endian order.

Official Meta INT4 was absent on this host. Supply its directory as a third script argument or reuse a completed BF16 reference with the diagnostic CLI.

```bash
build/diagnostic/ce-verify --shootout --qat "$qat_dir" \
    --reference /tmp/p3-run/gold --output /tmp/p3-run/qat
python3 scripts/p3-receipt.py /tmp/p3-run > /tmp/p3-run/receipt.json
```
