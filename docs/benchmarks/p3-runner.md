# Arclight · Phase 3.3 Glimmer verification on the Arc Pro B70

The [run receipt](p3-runner.json) contains the raw generated text, timing and sensor samples, chunk hashes, fault locations and SHA-256 values for the embedded kernels. The [full replay](p3-replay.txt) includes every A/C tap, both fixed-input CPU checks, all 52 cumulative CPU residual comparisons and the final distribution metrics.

## Reproduce

Build both presets on the B70 with `ocloc` available. The CLI uses OpenSSL's libcrypto for SHA-256. Check GPU occupancy before the run.

```bash
m=~/llm/models/muse-glimmer/Muse-Glimmer-1.5-30B
q=$m-exl3-4.0bpw
build/release/ce-verify --generate "$q" \
  --prompt "Write a concise C++20 function to check if a number is prime." --max-tokens 64
build/release/ce-verify --check-chunk-parity "$q"
build/diagnostic/ce-verify --abc --bf16 "$m-BF16" --quant "$q"
build/diagnostic/ce-verify --test-faults --quant "$q"
```

The default KV format is `bf16`. Select `--kv int8`, `--kv q4_g64` or `--kv q4_gs32` to change the 13 global layers. Local layers always use BF16 rings.

## Read the measurements

- Generation uses greedy decoding with the low reasoning strength chat template and an omitted current date. The first token comes from prefill. Decode rates cover the remaining steps. The sensor sample starts after prefill. The 64-token cap includes framing tokens and can truncate code.
- Token hashes cover little-endian uint32 IDs. The parity check compares all final prompt logits and then eight generated IDs using whole-prompt, three-token and single-token input. Each ABC hash covers the single greedy prediction after the prompt.
- ABC defaults to BOS followed by `Hello` without chat framing. Use `--prompt` to change it. KL and NLL are in nats over the final position's 202,048 logical logits. The reference token is A's argmax. This measures one next-token prediction.
- A streams BF16 matrix slices through 16 MiB pinned and device buffers, keeping the BF16 KV cache, norms and activations resident. The runner processes at most 32 positions per block. Longer ABC prompts read the BF16 weights again for each block.
- B independently decodes on-disk weights on CPU. It models A8 preparation and the FP32 EXL3 butterflies, accumulates dot products in FP64 and evaluates normalization, attention and nonlinearities in FP64. The cumulative result feeds each CPU residual to the next layer. The additional fixed-input checks use the same incoming residual as C at layer 3. The `fp32_seams` variant models the two SIMD16 RMSNorm reductions, FP32 residual addition and SwiGLU rounding while retaining CPU weight decoding and FP64 accumulation.
- C runs the packed checkpoint. The `MlpResidual` tap is the block output. Post-norm taps replay the fused GPU operation with a zero residual to isolate the BF16 contribution. Relative L2 uses the first named run as denominator. The padded EXL3 columns never enter the comparison.
- Both presets check synthetic EXL3 and fractional QAT blocks with real feature widths and 192 logical tokens. The tests compare CPU and GPU logits, exercise the padded head and check the same production SHA-256 in each preset. Hosts without `ocloc` run CPU fixtures and attention oracle checks only.

## Results on the default prompt

The BF16 forward took 28.3218 s. The quantized GPU forward took 20.6213 s including weight loading. All three runs predicted token 24. The 52-layer FP64 CPU trajectory and GPU trajectory differ numerically. Replaying the incoming residual independently with FP32 rounding at the layer boundaries reproduced all 13,312 output elements at layers 0 and 3.

| Comparison | Full-vocabulary KL | Top-five intersection |
|---|---:|---:|
| BF16 to EXL3 GPU | 0.0196793286726 | 4/5 |
| EXL3 CPU to EXL3 GPU | 0.00136373297345 | 4/5 |
| BF16 to EXL3 CPU | 0.0190988583965 | 4/5 |

The separate KV checks used the generation prompt with BOS and no chat framing. They compared whole-prompt prefill against serial decoding within each format. The B70 had no full Meta INT4 checkpoint, so QAT results are limited to the synthetic fixture.
