# Arclight · Wide-tree speculative decoding on Intel Arc Pro B70

Correcting the draft head restored multi-token acceptance on Muse Glimmer 1.5 30B. All **160 speculative runs** matched the corresponding serial token hashes across the two targets. Together they cover 32,292 generated IDs. The separate parity check passed **36/36**. The [JSON receipt](p4-speculative.json) records 176 suite trials, 72 precision controls, 40 earlier EXL3 trials, the prior baseline and build evidence from `compute-b70` on 2026-12-22.

## W23 before and after

Each row pools four prompts covering arithmetic, C++ code, a JSON edit and prose, with a cap of 256 IDs. Copy is off. τ counts emitted IDs per step, including the bonus. The prior DBlaze-P8 run used S4 and the target transform. The new run uses mixed S8/S4 and raw draft scores.

| Target | T | Scoring | Prior τ → new τ | Prior → new tok/s | Serial tok/s | New speedup |
|---|---:|---|---:|---:|---:|---:|
| Meta INT4 QAT | 0 | BestFirstTemp | 2.82 → 6.78 | 62.74 → 144.29 | 34.48 | 4.18× |
| Meta INT4 QAT | 0 | ZE | 2.35 → 5.97 | 52.23 → 126.76 | 34.48 | 3.68× |
| Meta INT4 QAT | 1 | BestFirstTemp | 2.81 → 6.39 | 62.40 → 135.46 | 34.48 | 3.93× |
| Meta INT4 QAT | 1 | ZE | 2.51 → 6.29 | 55.55 → 133.16 | 34.48 | 3.86× |
| EXL3 5.0 bpw | 0 | BestFirstTemp | 2.85 → 7.24 | 43.61 → 108.98 | 22.30 | 4.89× |
| EXL3 5.0 bpw | 1 | BestFirstTemp | 2.73 → 5.86 | 41.69 → 88.12 | 22.26 | 3.96× |

The [DBlaze-P8 model card](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8/blob/ff85d86097ee20a480f9c28984e6dc101acdf048/README.md) reports W23 τ of 7.82 greedy and 6.58 sampled on one B70. Its GSM8K prompts, 600-token limit, INT8 KV and HTTP timings differ from this four-prompt, BF16 KV, decode-only comparison.

## Why acceptance changed

The draft top-16 kernel used Glimmer's target-only multiplier and softcap. The transform compresses differences between unary scores before the unscaled bigram term is added. This changes which children win and how the tree budget is allocated. It also changes the probabilities used by ZE. The fix passes raw FP32 draft logits to the selector. Target sampling still applies the multiplier and softcap.

With S4 fixed, changing the draft logits alone took QAT W23 best-first from **2.82 to 6.61** greedy and **2.81 to 6.29** sampled. Pooled throughput rose from **62.74 to 146.77** and **62.40 to 138.94 tok/s**, respectively. BF16 with the old transform still averaged less than three IDs per step. That isolates the score transform as the main cause.

### Precision controls

The following controls used the four suite prompts, QAT, W23, best-first, copy off and the same keyed sampler. BF16 keeps the drafter's projections dense. The target embeddings and head remain QAT throughout. This is an empirical reference for these prompts, so small variations above the BF16 result are possible.

| Draft weights | Draft head | Greedy τ / tok/s | Sampled τ / tok/s | Draft ms, greedy / sampled |
|---|---|---:|---:|---:|
| S4, prior receipt | Target transform | 2.82 / 62.74 | 2.81 / 62.40 | 6.64 / 6.65 |
| BF16 | Target transform | 2.81 / 15.60 | 2.76 / 15.35 | 139.02 / 139.03 |
| BF16 | Raw | 6.72 / 36.54 | 6.25 / 34.01 | 138.98 / 138.99 |
| S4 | Raw | 6.61 / 146.77 | 6.29 / 138.94 | 6.54 / 6.56 |
| S8, 128 GRF | Raw | 6.78 / 133.39 | 6.25 / 123.16 | 11.23 / 11.10 |
| S8, 256 GRF | Raw | 6.78 / 138.56 | 6.25 / 127.16 | 9.85 / 9.87 |
| Mixed S8/S4, 256 GRF | Raw | 6.78 / 144.25 | 6.39 / 133.81 | 7.95 / 8.32 |
| Mixed with Q and O in S4 | Raw | 6.84 / 146.12 | 6.49 / 138.10 | 7.73 / 7.75 |

The mixed layout keeps the three largest MLP matrices per layer in symmetric S4 and uses S8 for the context projection, both convolution projections and attention Q/K/V/O. Both use 256-weight groups. The S8 kernel shares a weight load across two eight-row DPAS operations, uses two subgroups per workgroup and accumulates rescaled group dots in FP32. The mixed layout met the acceptance and QAT latency goals in this control. All-S4 had higher throughput in this small sample. Moving Q and O to S4 also worked well. The small difference across four prompts did not justify changing the QAT configuration again.

The EXL3 shared head pushed the original mixed layout above the 9 ms budget. The selected EXL3 configuration keeps S8 for the target-feature projection `fc` and uses S4 for all active projections. It came within 2.2% of the measured dense reference in both settings. The table uses the same W23 best-first, copy-off prompts with the EXL3 target.

| EXL3 target, DBlaze-P8 | Greedy τ / tok/s | Sampled τ / tok/s | Draft ms, greedy / sampled |
|---|---:|---:|---:|
| Dense BF16 | 7.39 / 35.92 | 5.99 / 29.28 | 140.76 / 140.82 |
| QAT layout | 7.17 / 106.43 | 5.95 / 87.91 | 9.23 / 9.30 |
| S8 context projection only | 7.24 / 109.09 | 5.86 / 88.28 | 8.42 / 8.39 |

### Equation audit

The reference is B-Line revision `ad40c36` and the local DBlaze-P8 checkpoint. The receipt includes the checkpoint configuration hash and all 22 norm tensor means and population standard deviations. The comparison checks equations and alignment. B-Line rounds some convolution intermediates, Q/K preparation, selector products and head keys to BF16 where this implementation keeps FP32.

* **Convolution.** For each normalized sublayer input, one [1664, 6656] projection supplies four slices of 416 group weights. Slice `2*phase + tap` adds to the matching row of [2, 2, 6656]. Tap 0 uses the current row and tap 1 uses the previous row, zero at the first row. Both use the current row's coefficients. Phase 0 precedes attention or SwiGLU. Phase 1 follows the output or down projection, before the residual add. See [convolution](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/kernels/drafter/dflash.cpp#L89-L109) and [sublayer order](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/arch/common/dflash.cpp#L1012-L1045).
* **Features.** The five consecutive 6,656-channel segments are the outputs after the second residual add of zero-based layers 1, 13, 25, 37 and 49. B-Line [captures the preceding layer at the next layer's entry](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/arch/muse/engine_model.cpp#L2280-L2287). The draft gathers raw anchor and mask embeddings. The [context projection and hidden norm](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/arch/common/dflash.cpp#L941-L977) feed every layer's K and V.
* **Norms and attention.** DBlaze sets `use_gemma_norm=false`. Input, post-attention, Q, K, hidden and final RMSNorm all multiply by the learned weight with ε=1e−5. Layer 0 input weights have mean 0.0293 and σ 0.0336, while hidden and final means are 0.3439 and 0.5043. A small mean alone does not establish centered scaling. Q/K means span 0.8977–1.5036. The draft uses [1/√128 attention](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/kernels/drafter/dflash.cpp#L367-L436) with 32 Q and 8 KV heads. The 3.87 factor belongs only to Glimmer.
* **Positions.** At proposal the committed prefix ends at `pos−1`. The [anchor is at pos](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/arch/muse/engine_model.cpp#L3102-L3109) and the masks occupy the next 15 positions. [Both K paths](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/kernels/drafter/dflash.cpp#L141-L177) use the same projection and half-split RoPE with θ=500000 at absolute positions. V stays unrotated. Query j sees context from max(0, pos+j−2047) through pos−1 and all 16 active rows. Verification supplies the anchor's target features and the accepted path. The last draw becomes the next uncommitted anchor.
* **Scores.** DBlaze sets `output_multiplier=1` and `final_logit_softcapping=null`. B-Line [feeds the shared head directly to top-k](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/arch/common/dflash.cpp#L1050-L1079). The rank-256 projection takes the final normalized hidden state with no further activation or norm. For depth d starting at 1, [the selector](https://github.com/nxtlvlyt/b-line/blob/ad40c36c11b493d2ff45b22087a65555df425b2e/src/kernels/drafter/dflash.cpp#L827-L850) adds the sum of `pred[parent] * hp[d] * succ[child]` to the raw unary score.
* **ZE.** The GPU uses `pos + parent_depth + 1`. The verifier uses `anchor_pos + keep + 1` before incrementing keep. Those positions agree, including after suffix bypasses. Both key the same uniform by seed, request, absolute position and vocabulary ID. [Equations 5 and 9](https://arxiv.org/html/2612.25280v1) give the target argmax of `log(p) − log(−log(u))` and draft log-softmax of `β log(u)/q` over the 16 children, with β=0.25. Both favor large uniforms. Only the exact target draw can emit an ID. Greedy draws ignore uniforms, so greedy ZE rows serve as controls.

## Matched sampling results

Both drafters used the same prompts, BF16 KV, full 202,048-token target head and copy off. T=1 uses top-k 64, top-p 0.95, seed 42 and request ID 0. Best-first uses a separate tree temperature of 1.4. Each percentage compares pooled decode rates at equal width.

| Target | Drafter | W | Best-first τ / tok/s | ZE τ / tok/s | ZE change |
|---|---|---:|---:|---:|---:|
| Meta INT4 QAT | DBlaze-P8 | 15 | 5.94 / 135.69 | 5.94 / 135.24 | -0.33% |
| Meta INT4 QAT | DBlaze-P8 | 23 | 6.39 / 135.46 | 6.29 / 133.16 | -1.69% |
| Meta INT4 QAT | assistant-shark | 15 | 5.81 / 132.07 | 5.94 / 135.24 | +2.40% |
| Meta INT4 QAT | assistant-shark | 23 | 6.15 / 129.48 | 6.15 / 129.46 | -0.02% |
| EXL3 5.0 bpw | DBlaze-P8 | 15 | 5.47 / 88.79 | 5.47 / 88.71 | -0.08% |
| EXL3 5.0 bpw | DBlaze-P8 | 23 | 5.86 / 88.12 | 5.78 / 86.87 | -1.42% |
| EXL3 5.0 bpw | assistant-shark | 15 | 5.62 / 89.09 | 5.51 / 87.20 | -2.12% |
| EXL3 5.0 bpw | assistant-shark | 23 | 5.99 / 88.32 | 5.86 / 86.35 | -2.23% |

ZE reduced the sampled W23 QAT deficit from 11.0% to 1.7%. Its 133 verification steps compare with 131 for best-first. ZE used three extra steps on math and saved one on coding. Prose and the edit took exactly the same number of steps under both scoring modes. At W15 the two QAT trees tied on steps. There is no consistent ZE speedup across this small panel.

DBlaze-P8 led assistant-shark on QAT W23 best-first by 2.4% greedy and 4.6% sampled. DBlaze-P8 draft time with copy off averaged 7.92–8.08 ms on QAT. The EXL3 range was 8.32–8.42 ms. The assistant-shark checkpoint used its own EXL3 weights throughout.

## JSON edit and suffix copy

The JSON edit asks the model to reproduce a tool call with one Boolean changed. A long match can bypass drafting and use a linear target graph for up to 31 candidates. Shorter matches add a deduplicated branch within the tree budget. The following rates are for the edit alone with QAT and DBlaze-P8.

| T | W | Scoring | Copy off tok/s | Copy on tok/s | Bypasses | τ off / on |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 15 | BestFirstTemp | 201.12 | 190.46 | 3 | 8.80 / 8.25 |
| 0 | 15 | ZE | 187.35 | 202.31 | 2 | 8.25 / 8.80 |
| 1 | 15 | BestFirstTemp | 239.49 | 241.77 | 4 | 10.60 / 10.60 |
| 1 | 15 | ZE | 227.22 | 241.23 | 4 | 10.10 / 10.60 |
| 0 | 23 | BestFirstTemp | 214.53 | 220.09 | 2 | 10.15 / 10.15 |
| 0 | 23 | ZE | 198.69 | 203.28 | 2 | 9.43 / 9.43 |
| 1 | 23 | BestFirstTemp | 233.98 | 250.29 | 3 | 11.16 / 11.78 |
| 1 | 23 | ZE | 234.03 | 238.73 | 4 | 11.16 / 11.16 |

## Complete timing and sensor results

All rows use BF16 KV and automatic graph replay. Best-first uses tree temperature 1.4. ZE uses β=0.25. Target T=1 applies top-k 64 and top-p 0.95 with seed 42 and request ID 0. T=0 selects the maximum softcapped logit. The drafter receives unnormalized target embeddings, target residuals from layers 1, 13, 25, 37 and 49, and the full 202,048-token target head.

Rates exclude prefill and its first output ID. Pooled speed divides total decoded IDs by total decode time. Median speed is the median of the four within-prompt median step rates. τ counts committed IDs per step, including the bonus and final partial step. Times are step-weighted host means. Verify includes target sampling. Commit updates target KV, draft context and suffix state. Serial forward time appears under verify.

### Meta INT4 QAT

| Mode | T | Pooled / median tok/s | τ | Draft / verify / commit ms | Peak GiB | MHz | Board W | Pkg / VRAM °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serial | 0 | 34.48 / 34.42 | 1.00 | 0.00 / 29.00 / 0.00 | 17.09 | 2800 | 181.5 | 61.0 / 65.0 |
| W15 Best-first | 0 | 142.06 / 156.72 | 6.20 | 7.92 / 34.07 / 1.66 | 17.20 | 2800 | 193.3 | 64.2 / 72.0 |
| W15 Best-first + copy | 0 | 141.20 / 104.70 | 6.15 | 7.67 / 34.24 / 1.68 | 17.22 | 2800 | 195.7 | 65.0 / 72.0 |
| W15 ZE | 0 | 127.15 / 114.36 | 5.56 | 7.96 / 34.05 / 1.68 | 17.22 | 2800 | 197.4 | 65.2 / 72.0 |
| W15 ZE + copy | 0 | 129.53 / 96.08 | 5.63 | 7.72 / 34.13 / 1.64 | 17.22 | 2800 | 196.8 | 65.2 / 73.0 |
| W15 Best-first shark | 0 | 140.21 / 114.47 | 6.15 | 8.48 / 34.06 / 1.35 | 17.58 | 2800 | 208.1 | 59.0 / 63.0 |
| W15 ZE shark | 0 | 130.84 / 120.03 | 5.76 | 8.55 / 34.06 / 1.38 | 17.58 | 2800 | 207.5 | 61.5 / 66.0 |
| W23 Best-first | 0 | 144.29 / 187.86 | 6.78 | 7.99 / 37.27 / 1.73 | 17.22 | 2800 | 207.3 | 66.0 / 74.0 |
| W23 Best-first + copy | 0 | 144.77 / 187.22 | 6.78 | 7.78 / 37.29 / 1.77 | 17.22 | 2800 | 206.0 | 66.0 / 74.0 |
| W23 ZE | 0 | 126.76 / 145.64 | 5.97 | 8.02 / 37.28 / 1.80 | 17.22 | 2800 | 204.6 | 65.8 / 74.0 |
| W23 ZE + copy | 0 | 127.35 / 136.99 | 5.97 | 7.79 / 37.29 / 1.80 | 17.22 | 2800 | 205.5 | 66.0 / 74.0 |
| W23 Best-first shark | 0 | 140.92 / 157.85 | 6.67 | 8.49 / 37.36 / 1.46 | 17.60 | 2800 | 220.3 | 65.5 / 70.0 |
| W23 ZE shark | 0 | 127.03 / 136.46 | 6.02 | 8.49 / 37.35 / 1.51 | 17.60 | 2800 | 215.9 | 65.8 / 72.0 |
| Serial | 1 | 34.48 / 34.42 | 1.00 | 0.00 / 29.00 / 0.00 | 17.09 | 2800 | 183.5 | 63.8 / 70.0 |
| W15 Best-first | 1 | 135.69 / 149.59 | 5.94 | 8.02 / 34.12 / 1.61 | 17.22 | 2800 | 195.1 | 65.5 / 74.0 |
| W15 Best-first + copy | 1 | 136.08 / 148.86 | 5.94 | 7.70 / 34.28 / 1.65 | 17.22 | 2800 | 196.6 | 65.5 / 74.0 |
| W15 ZE | 1 | 135.24 / 162.49 | 5.94 | 8.08 / 34.16 / 1.65 | 17.22 | 2800 | 195.2 | 65.8 / 74.0 |
| W15 ZE + copy | 1 | 136.69 / 162.10 | 5.98 | 7.74 / 34.33 / 1.66 | 17.22 | 2800 | 196.5 | 65.8 / 74.0 |
| W15 Best-first shark | 1 | 132.07 / 131.50 | 5.81 | 8.53 / 34.14 / 1.34 | 17.58 | 2800 | 210.0 | 63.2 / 68.0 |
| W15 ZE shark | 1 | 135.24 / 137.11 | 5.94 | 8.45 / 34.16 / 1.28 | 17.58 | 2800 | 211.0 | 64.5 / 69.5 |
| W23 Best-first | 1 | 135.46 / 180.48 | 6.39 | 7.99 / 37.41 / 1.77 | 17.22 | 2800 | 203.3 | 65.8 / 74.0 |
| W23 Best-first + copy | 1 | 135.89 / 160.95 | 6.39 | 7.74 / 37.48 / 1.80 | 17.22 | 2800 | 206.0 | 65.8 / 74.0 |
| W23 ZE | 1 | 133.16 / 154.07 | 6.29 | 8.02 / 37.44 / 1.80 | 17.22 | 2800 | 205.2 | 65.8 / 74.0 |
| W23 ZE + copy | 1 | 132.70 / 149.68 | 6.25 | 7.77 / 37.49 / 1.81 | 17.22 | 2800 | 206.4 | 66.0 / 74.0 |
| W23 Best-first shark | 1 | 129.48 / 132.72 | 6.15 | 8.55 / 37.50 / 1.47 | 17.60 | 2800 | 218.8 | 65.8 / 72.0 |
| W23 ZE shark | 1 | 129.46 / 143.16 | 6.15 | 8.60 / 37.52 / 1.42 | 17.60 | 2800 | 216.5 | 65.5 / 72.0 |

### EXL3 5.0 bpw

| Mode | T | Pooled / median tok/s | τ | Draft / verify / commit ms | Peak GiB | MHz | Board W | Pkg / VRAM °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serial | 0 | 22.30 / 22.29 | 1.00 | 0.00 / 44.84 / 0.00 | 21.46 | 2800 | 262.1 | 61.5 / 62.5 |
| W15 Best-first | 0 | 111.45 / 139.37 | 6.84 | 8.32 / 51.80 / 1.29 | 21.83 | 2800 | 261.3 | 68.0 / 72.5 |
| W15 ZE | 0 | 95.56 / 77.36 | 5.87 | 8.38 / 51.74 / 1.35 | 21.83 | 2800 | 259.8 | 68.0 / 73.5 |
| W15 Best-first shark | 0 | 109.75 / 134.02 | 6.91 | 9.79 / 51.77 / 1.38 | 22.21 | 2800 | 263.5 | 57.2 / 56.0 |
| W15 ZE shark | 0 | 100.55 / 78.32 | 6.32 | 9.81 / 51.70 / 1.36 | 22.21 | 2800 | 265.4 | 62.5 / 62.0 |
| W23 Best-first | 0 | 108.98 / 174.27 | 7.24 | 8.42 / 56.48 / 1.56 | 21.84 | 2792 | 264.2 | 68.0 / 74.0 |
| W23 ZE | 0 | 97.08 / 98.14 | 6.43 | 8.35 / 56.45 / 1.45 | 21.84 | 2792 | 261.8 | 68.0 / 74.0 |
| W23 Best-first shark | 0 | 104.00 / 138.89 | 7.04 | 9.80 / 56.42 / 1.46 | 22.23 | 2796 | 268.4 | 68.0 / 70.5 |
| W23 ZE shark | 0 | 98.38 / 83.84 | 6.66 | 9.80 / 56.40 / 1.51 | 22.23 | 2796 | 266.3 | 68.0 / 72.0 |
| Serial | 1 | 22.26 / 22.23 | 1.00 | 0.00 / 44.92 / 0.00 | 21.46 | 2796 | 268.7 | 67.8 / 71.5 |
| W15 Best-first | 1 | 88.79 / 64.94 | 5.47 | 8.41 / 51.83 / 1.36 | 21.83 | 2796 | 264.4 | 68.0 / 74.0 |
| W15 ZE | 1 | 88.71 / 65.89 | 5.47 | 8.39 / 51.87 / 1.40 | 21.83 | 2796 | 260.0 | 68.0 / 74.0 |
| W15 Best-first shark | 1 | 89.09 / 63.83 | 5.62 | 9.79 / 51.88 / 1.42 | 22.21 | 2800 | 266.6 | 65.8 / 67.0 |
| W15 ZE shark | 1 | 87.20 / 79.22 | 5.51 | 9.87 / 51.94 / 1.34 | 22.21 | 2796 | 266.6 | 67.8 / 70.0 |
| W23 Best-first | 1 | 88.12 / 68.12 | 5.86 | 8.42 / 56.61 / 1.51 | 21.84 | 2796 | 263.2 | 68.0 / 74.0 |
| W23 ZE | 1 | 86.87 / 68.58 | 5.78 | 8.41 / 56.61 / 1.51 | 21.84 | 2800 | 263.2 | 68.0 / 74.0 |
| W23 Best-first shark | 1 | 88.32 / 66.67 | 5.99 | 9.79 / 56.51 / 1.55 | 22.23 | 2800 | 267.7 | 68.0 / 72.0 |
| W23 ZE shark | 1 | 86.35 / 83.85 | 5.86 | 9.86 / 56.57 / 1.47 | 22.23 | 2787 | 268.3 | 68.0 / 72.0 |

All speculative rows use DBlaze-P8 except rows marked shark. Each trial follows a nine-ID warmup and reset. The suite keeps serial and draft runners resident, so even serial memory includes the drafter. Peak GiB is sampled device-wide usage during decode. Clocks and temperatures average one reading per prompt. Board power averages four roughly 100 ms energy windows. Single runs on four prompts provide limited evidence about small differences.

## Earlier batched QAT prefill

These prefill numbers are carried forward from Wave 3. At M=1,024 the two gate operations take 104 launches across 52 layers, down from 106,496. The second grid dimension selects the row of the stacked projection. A matched repeat of the [earlier coding-chat prefill](p4-qat-vs-exl3-shootout.md) used one equal-length warmup and one timed pass at each length. Both output hashes matched. The pooled and median rates coincide for each single pass. VRAM was read at completion.

| IDs | Prior tok/s | New tok/s | Change | GiB | MHz | Board W | Pkg / VRAM °C | Next ID SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 1157.87 | 1777.78 | +53.5% | 15.30 | 2783 | 271.0 | 50 / 44 | `f0add6bf19ea0b35cb961f16a304ce9811d8e372bb1016ea5df4722b90576f9a` |
| 16384 | 995.08 | 1379.06 | +38.6% | 15.45 | 2783 | 271.3 | 57 / 52 | `f8f10442a6addb5f81e60616b784e308412ee7e7cd18d27131c3b4bff4415e52` |

## Exactness and builds

The coding prompt ran for 64 IDs with DBlaze-P8. Each target used W=7, 15 and 23 with copy off and on. Greedy used best-first. Seeded sampling used both best-first and ZE. Every comparison checked the entire ID sequence against serial. Hashes cover all output IDs including the prefill draw, serialized as little-endian uint32.

| Target | T | Matched | Serial and speculative SHA-256 |
|---|---:|---:|---|
| Meta INT4 QAT | 0 | 6/6 | `3a28ed824991b7bb54edf3367f7e8b10c37ebe2d1e1fa8e75a76416a0023ae4d` |
| Meta INT4 QAT | 1 | 12/12 | `6b7aa7886812fe39e1575cadf7cfa8c7feee8b05d427c2ea90f413674098ce6a` |
| EXL3 5.0 bpw | 0 | 6/6 | `13ae35fd4f38f66d9a5369d306fa656d6163bbfd0c78b01b56e6bc6626430313` |
| EXL3 5.0 bpw | 1 | 12/12 | `572996a566500f5665b4a71c2b7c29c0aaa6241d815263513c339bbd9e57e67e` |

For the 256-ID cap, each hash below covers the complete output of the serial baseline and every matching speculative variant on the same prompt. Counts include the first draw and any stop token.

| Target | Domain | T | IDs | Matched variants | Token SHA-256 |
|---|---|---:|---:|---:|---|
| Meta INT4 QAT | math | 0 | 216 | 12 | `295663078271f40a2f0ebb5306a5481fc7ab1daddb4c18aea111049406ff4a91` |
| Meta INT4 QAT | coding | 0 | 199 | 12 | `170877585cb25bb89d7a8813edaeb88be0d17f1b86c60408d6449f990bbb4c62` |
| Meta INT4 QAT | edit | 0 | 133 | 12 | `036c4899f7c2f36fbf866c740ef91afcd298b4dd0daabe7dee53af9e2f9ac7f1` |
| Meta INT4 QAT | prose | 0 | 256 | 12 | `0ac761f6e58eca4ef6e1f83983c3a23bb53468197157161a8395847ef9baeee8` |
| Meta INT4 QAT | math | 1 | 228 | 12 | `3e5ce3e6f362f3f4e1027dea5bd7a172c5d72e7df138f0712c43ab63ba1aeeb0` |
| Meta INT4 QAT | coding | 1 | 144 | 12 | `f8a7958e745d7c8f0b1c363080b478d5c3ddb7fbb55d8a73d8ffa0ecb8b5c39a` |
| Meta INT4 QAT | edit | 1 | 213 | 12 | `c4fd0266ca803d2daed938dc33e7c374fa75cf605786f996265bd61b70ca62ba` |
| Meta INT4 QAT | prose | 1 | 256 | 12 | `4880cb41a6051467c07b517593037750252166fbe39792d07a0f9767b1620a50` |
| EXL3 5.0 bpw | math | 0 | 213 | 8 | `94e22c9b44568d69f9989dbbb4e450910b36ac097528e17d828ad03c873bc9cd` |
| EXL3 5.0 bpw | coding | 0 | 149 | 8 | `14fb4211ef81159f1868d419ce18f2ba3b4acd7db83eeb952eef2871668186db` |
| EXL3 5.0 bpw | edit | 0 | 132 | 8 | `f9b288d23b5c8df2515e17288b6e293f81b0de7bf1860ee8d03f7c9fc8312e45` |
| EXL3 5.0 bpw | prose | 0 | 256 | 8 | `b0fa8965dcb89374bfc5aa166573254cc86d2d24bc6f9a2d4a7c839d90159a5c` |
| EXL3 5.0 bpw | math | 1 | 230 | 8 | `cb08784c8f02c5a790d7f8fb87ea6966be83bfde0ee41b8b096996e3c903cdb9` |
| EXL3 5.0 bpw | coding | 1 | 196 | 8 | `945fe26cf60d020839330877950c048dd0b3f5703db012ab8407ada0a5a73e33` |
| EXL3 5.0 bpw | edit | 1 | 137 | 8 | `96f991ab12f95142a1ded8e986764359916877d49c0fa8819f1491f7b64067ed` |
| EXL3 5.0 bpw | prose | 1 | 256 | 8 | `cc15fb2f728d7ce4080b783adfff83d168e5ce8f4206ad041e08e400522aa22b` |

Both local builds passed 10/10 CTests without `ocloc`, using Unix Makefiles. Both B70 presets passed 15/15. All four builds were warning-free. SHA-256 checks of the embedded raw zebin bytes matched for all 21 modules across release and diagnostic. Only the planted spill control spilled (5,056 B). DFlash-2 used 256 GRFs, 4,480 B SLM and 0 B spill. The gate module used 128 GRFs, 80,000 B SLM and 0 B spill.

The final build changed the host weight selection for DBlaze-P8 with the EXL3 target. Both parity suites and all 40 trials for that pairing were run again. The other 136 trials used the preceding build with identical embedded kernels and unchanged weight selection. The receipt identifies both executables. A separate cold `--draft-bf16` smoke test at W31 with ZE and suffix copy matched the sampled QAT coding hash above. The JSON includes the full sensor and timing record.

## Reproduction

Build the release and diagnostic presets on the B70 and run CTest on each. Check the render device, `xe-serve` and port 8000 before running the following from the checkout with the GPU free.

```bash
r=$HOME/llm/models/muse-glimmer
m=$r/Muse-Glimmer-1.5-30B
v=build/release/ce-verify
for t in INT4 exl3-5.0bpw; do
    "$v" --check-spec-parity "$m-$t" --drafter "$r/DBlaze-P8" --max-tokens 64
done
"$v" --generate "$m-INT4" --drafter "$r/DBlaze-P8" --tree-width 23 --tree-temp 1.4 \
    --ze --suffix-copy --temp 1 --top-k 64 --top-p 0.95 --seed 42 --kv bf16 \
    --max-tokens 256 --prompt 'Write a concise C++20 function to check if a number is prime.'
```

To replay the suite, run one process per target and drafter pair with `--bench-spec "$checkpoint" --drafter "$draft" --warmup --kv bf16 --max-tokens 256 --seed 42 --tree-temp 1.4 --top-k 64 --top-p 0.95`. Feed a line per trial in the form `width temperature ze suffix prompt`, using 0 or 1 for flags and width 0 for serial. The JSON trial order is QAT, EXL3, QAT with shark, then EXL3 with shark. Serial trials use the DBlaze-P8 process. Add `--draft-bf16` for the dense DBlaze-P8 reference. Each trial references its exact prompt by domain. For the prefill harness use the coding chat, repeat its IDs cyclically and call `prefill`, `reset`, then time `prefill` again.
