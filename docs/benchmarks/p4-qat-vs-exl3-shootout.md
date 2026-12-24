# Arclight · Official Meta INT4 QAT vs EXL3 on the Arc Pro B70

Measured on `compute-b70` on 2026-12-22 with Muse Glimmer 1.5 30B. [JSON measurements and replay harnesses](p4-qat-vs-exl3-shootout.json)

**Meta INT4 QAT had the fastest decode at 34.69 tok/s** (1.55× EXL3 4.0). Its mean KL from BF16 was 3.11× that of EXL3 4.0. QAT reproduced two of four BF16 continuations. EXL3 5.0 reproduced 4/4 at 22.39 tok/s. EXL3 6.0 had the lowest KL, while 4.0 led on long prefill. These four short comparisons measure agreement with BF16, including chat framing. They do not establish general task accuracy.

## Quality and speed

| Weights | Mean KL | Exact 32 IDs | Peak GiB | Decode tok/s | M=16 ms | M=24 ms | 4K tok/s | 16K tok/s | 32K tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 streamed | 0.000000 | reference | 29.36 | — | — | — | — | — | — |
| Meta INT4 QAT | 0.016319 | 2/4 | 15.33 | 34.69 | 36.15 | 40.72 | 1,158 | 995 | 820 |
| EXL3 4.0 | 0.005255 | 3/4 | 17.19 | 22.43 | 50.08 | 53.90 | 1,314 | 1,091 | 895 |
| EXL3 5.0 | 0.001535 | 4/4 | 20.19 | 22.39 | 50.80 | 55.26 | 1,303 | 1,083 | 890 |
| EXL3 6.0 | 0.000528 | 4/4 | 23.19 | 16.71 | 65.62 | 70.36 | 1,186 | 1,001 | — |

Decode uses graph replay and top-64 readback. Verify columns are mean wall times for all 52 layers and the all-row LM head. Peak GiB is the maximum sampled device-wide usage during four-domain decode. The streamed BF16 reference requires diagnostic execution and has no graph or wide DPAS path. Its Phase 3.4 full-logit pooled / median rate was 0.59 / 0.60 tok/s. The 32K extension covered QAT and EXL3 4.0 / 5.0.

| Weights | KL mean / median | Mean ΔNLL | Top-1 | Top-5 overlap | Full-logit tok/s pooled / median |
|---|---:|---:|---:|---:|---:|
| BF16 streamed | 0.000000 / 0.000000 | +0.000000 | 100.00% | 100.00% | 0.59 / 0.60 |
| Meta INT4 QAT | 0.016319 / 0.014514 | +0.019586 | 96.88% | 82.81% | 33.91 / 34.15 |
| EXL3 4.0 | 0.005255 / 0.004546 | +0.001390 | 99.22% | 89.84% | 22.12 / 22.21 |
| EXL3 5.0 | 0.001535 / 0.001443 | +0.000959 | 100.00% | 93.28% | 22.05 / 22.17 |
| EXL3 6.0 | 0.000528 / 0.000538 | +0.000434 | 100.00% | 95.31% | 16.52 / 16.58 |

All four quantized checkpoints were scored live against the [Phase 3.4 BF16 reference](p3-quality-shootout.md). The original binary headers, sizes, reference IDs, published hashes and tokenizer were checked. Each model saw the same rendered coding, math, prose and weather-tool prompts. The 664-ID tool prompt takes the Phase 4 DPAS path on the quantized models. The other three prompts use short prefill. This can change results relative to Phase 3.

Each candidate scored 32 BF16 greedy prefixes per prompt over all 202,048 softcapped logits. KL(BF16 ‖ candidate) and candidate minus BF16 NLL on the BF16 argmax are in nats. KL median is across four prompt means. Top-5 is set intersection divided by five. Exactness compares independent greedy IDs. The full-logit columns cover 31 decode calls per prompt, pooled over four prompts and the median of prompt medians.

## QAT verification

The loader accepted 418 language-model modules. It preserves the original packed codes and fractional group-256 offsets via signed INT4 repacking and BF16 group-sum correction. **Recipe caveat** — Meta specifies per-token FP16 activation scales and fractional Q4 group-32 global KV. This engine and its CPU reference use A8 per group of 256 with FP32 scales in the GPU kernel. The weight comparison fixes KV to BF16. The results describe the official weights in this engine.

| Domain | Mean KL | Mean ΔNLL | Top-1 | Top-5 | First differing ID index |
|---|---:|---:|---:|---:|---:|
| coding | 0.034253 | +0.047930 | 90.62% | 79.38% | 16 |
| math | 0.001995 | -0.001099 | 100.00% | 87.50% | exact |
| prose | 0.018192 | +0.015487 | 96.88% | 83.75% | 27 |
| tool | 0.010836 | +0.016025 | 100.00% | 80.63% | exact |

Indices start at zero. The coding prompt was “Write a concise C++20 function to check if a number is prime.”

- Graph and direct submission produced identical text and SHA-256 `9f0be7fdfc0131f393b8f6f09b032c6190b081e020aad9d88345b2ebdcc89ff3` for 32 IDs at 34.69 and 33.78 tok/s respectively.
- Both modes also matched through end of turn at 199 IDs, SHA-256 `170877585cb25bb89d7a8813edaeb88be0d17f1b86c60408d6449f990bbb4c62`.
- On the raw prompt, widths 16, 3 and 1 gave identical final logits and eight continuation IDs, SHA-256 `c81151c1049e71d4b4f9bdcf86ea9729c454cb92c9384f86e481b5d2d795c1a1`.

The generated answer follows, with chat markers removed. It compiled as C++20 and matched a trial-division oracle from −2 through 10,000. The loop condition can overflow signed `long long` near its maximum.

```cpp
bool isPrime(long long n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (long long i = 3; i * i <= n; i += 2)
        if (n % i == 0) return false;
    return true;
}
```

### BF16 GPU (A), independent QAT CPU (B) and QAT GPU (C)

For BOS plus “Hello”, A, B and C all selected ID 24. B and C shared the entire top-five set. Final KL was 0.002754 for B ‖ C and 0.067641 for A ‖ C. The accumulated B/C logit relative L2 was 0.05344.

| Fixed-input MLP residual | B/C unequal with FP32 seams | Max abs | Relative L2 | FP64 seams relative L2 |
|---|---:|---:|---:|---:|
| Layer 0, local | 1 / 13,312 | 1.1921e−7 | 4.2191e−10 | 1.3825e−5 |
| Layer 3, global | 1 / 13,312 | 0.0078125 | 1.4971e−5 | 1.4971e−5 |

**The residuals were close but differed bitwise.** A second four-layer capture localized the differences to row 0 column 5737 at layer 0 and row 1 column 1394 at layer 3. The BF16 codes differed by one and two steps respectively. B uses `ref_cpu::qat_matmul` with independent CPU accumulation. For layer 3 both calculations take C’s layer 2 residual. The JSON separates these comparisons from cumulative drift over 52 layers.

## Retrieval with QAT weights

All six next-token checks returned ` silver` (27010). The needle was at token 876 or 3,090. Each is a single prompted recall beyond the local window. Only the 13 global layers change KV format. The table gives divergence from QAT with BF16 KV at that length and the allocated KV buffers at the end of prefill.

| Global KV | 4K / 16K hits | 4K KL | 16K KL | 4K / 16K MiB |
|---|---:|---:|---:|---:|
| BF16 | yes / yes | 0.000000 | 0.000000 | 131.22 / 287.22 |
| INT8 | yes / yes | 0.001720 | 0.000788 | 106.84 / 189.72 |
| Rotated Q4_g64 | yes / yes | 0.000742 | 0.001733 | 93.84 / 137.72 |

The CLI accepts `--niah` only with EXL3. An external diagnostic harness called the same `haystack` and `measure` functions with QAT. All prompt hashes matched Phase 3.4. A second process opened the GPU during the initial pass, so the reported rows come from a repeat with the device free. Both passes gave identical token hashes and scores. [EXL3 5.0 also passed these six checks in Phase 3.4](p3-quality-shootout.md#global-kv-precision-with-fixed-exl3-50-weights).

## Graph replay and verify budget

| Weights | Pooled / median tok/s | MHz | Board W | Package / VRAM °C | M=16 mean / median ms | M=24 mean / median ms |
|---|---:|---:|---:|---:|---:|---:|
| Meta INT4 QAT | 34.69 / 34.69 | 2800 | 174.8 | 51 / 54 | 36.15 / 36.15 | 40.72 / 40.83 |
| EXL3 4.0 | 22.43 / 22.43 | 2800 | 234.0 | 55 / 54 | 50.08 / 50.08 | 53.90 / 54.00 |
| EXL3 5.0 | 22.39 / 22.39 | 2800 | 263.7 | 56 / 56 | 50.80 / 50.80 | 55.26 / 55.44 |
| EXL3 6.0 | 16.71 / 16.70 | 2800 | 239.2 | 60 / 60 | 65.62 / 65.62 | 70.36 / 70.49 |

QAT spends 1.25 serial decode steps on a width-16 verify and 1.41 on width 24. Widening W from 15 to 23 costs 4.57 ms per call here. A speculative implementation still has to cover draft generation, selection and commit. Accepted-token throughput depends on the proposals.

- Release, BF16 KV, automatic graph backend. Warm the 156-ID coding chat and eight decode steps, reset and time 31 calls. The first prediction comes from prefill. One asynchronous sensor read per workload samples clock and temperatures, with board power measured over about 100 ms.
- For each width, warm two calls. Each of four repetitions starts with the coding chat, followed by four consecutive linear `verify_rows` calls on its first M IDs. The 16 timed calls stay in one split bucket. All rows return top-64. This measures forward cost at short context without a draft or tree commit.
- Long prefill repeats the same chat IDs in 1,024-row chunks with DPAS attention and last-row prediction. The harness times one pass after equal-length warmup for 4K and 16K. The 32K pass follows 16K and includes KV growth. QAT uses `qat_gemm`, with separate per-row gate and SwiGLU launches. EXL3 dispatches per tensor and uses a 6-bit head across these checkpoints.

## Where a decode step goes

| Weights | Kernels | Linear | Attention | Seams | Head + ranking | Other | Wall | Host wait¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Meta INT4 QAT | 786 | 23.379 | 1.115 | 2.813 | 1.236 | 1.003 | 29.546 | 29.540 |
| EXL3 4.0 | 2036 | 37.939 | 1.139 | 2.761 | 2.397 | 2.177 | 46.413 | 46.407 |

Times in ms from one separately instrumented regular-list replay at position 157. Level Zero kernel events add overhead. Linear includes activation packing and rotations. Attention includes QK preparation, KV writes and split merge. Seams include embedding, norms, residuals, gating and SwiGLU. Other is wall time minus kernel timestamps and includes copies, gaps, host work and event overhead.

¹ The synchronous host wait overlaps device execution. Adding it to the stages would count that work twice. The production timing above uses no kernel events.

Linear projections account for 14.56 ms of the 16.87 ms difference in these profiled steps. On QAT, the 104 fused post-norm/residual/pre-norm launches alone took 2.54 ms, over twice the entire attention stage. They are the first non-linear target to investigate. The uninstrumented graph run spent about 0.006 ms per QAT step outside the host wait. Isolating synchronization overhead inside the wait would require a separate measurement.

## Reproduction

Use the Phase 4.1 / 4.3a release and diagnostic builds. The receipt includes source and executable hashes, the matching embedded modules for both presets, and the temporary harness sources as arrays of lines. All production kernels reported 0 B spill. Only the planted spill control reported a nonzero value. The engine needed no edits. Both local presets passed 9/9 on rerun. The existing B70 logs for both measured builds showed 14/14. EXL3 4.0 attempts overlapping other GPU activity were discarded.

With the render device free, set `b` to the build checkout root and `gold` to the Phase 3.4 gold directory. Use a fresh working directory. Recheck `xe-serve`, port 8000 and the render node between runs.

```bash
m=~/llm/models/muse-glimmer/Muse-Glimmer-1.5-30B
q=$m-INT4
v=$b/build/release/ce-verify
d=$b/build/diagnostic/ce-verify
p='Write a concise C++20 function to check if a number is prime.'
"$v" --check-chunk-parity "$q"
"$d" --abc --bf16 "$m-BF16" --quant "$q"
for n in 32 1024; do
    "$v" --generate "$q" --warmup --prompt "$p" --max-tokens "$n"
    "$v" --generate "$q" --warmup --prompt "$p" --max-tokens "$n" --no-graph
done
"$d" --shootout --qat "$q" --reference "$gold" --output qat
for i in 4 5 6; do
    "$d" --shootout --quant "$m-exl3-${i}.0bpw" --reference "$gold" --output "exl$i"
done
```

Extract the harness files in the fresh working directory and set the build root for the compile script. The harnesses link the existing C++ libraries. Python only unpacks the archived source lines.

```bash
python3 - "$b/docs/benchmarks/p4-qat-vs-exl3-shootout.json" <<'PYTHON'
import json, pathlib, sys
files = json.load(open(sys.argv[1]))["provenance"]["external_harness"]
for name in ("compile", "needle.cpp", "delta.cpp", "speed.cpp", "profile.hpp"):
    pathlib.Path(name).write_text("\n".join(files[name]) + "\n")
PYTHON
printf 'b=%q\n' "$b" > env
bash compile diagnostic needle
bash compile diagnostic delta
bash compile release speed
./delta "$q"
./needle "$q" retrieval
./speed "$q" 32768 profile
./speed "$m-exl3-4.0bpw" 32768 profile
./speed "$m-exl3-5.0bpw" 32768
./speed "$m-exl3-6.0bpw" 16384
```
