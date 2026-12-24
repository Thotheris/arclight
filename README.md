![An arc of blue and cyan light over a silicon die](docs/assets/arclight-banner.jpg)

<h1 align="center">Arclight</h1>

<p align="center">
  C++20 inference for <strong>Meta Muse Glimmer 1.5 30B</strong> on one <strong>Intel Arc Pro B70</strong>.<br>
  Direct Level Zero · Meta INT4 QAT and EXL3 · OpenAI and Anthropic APIs · No Python runtime
</p>

<p align="center">
  <a href="#run-arclight"><strong>Run Arclight</strong></a> ·
  <a href="#performance">Performance</a> ·
  <a href="#hermes-agent">Hermes Agent</a> ·
  <a href="#architecture-at-a-glance">Architecture</a> ·
  <a href="#documentation--research">Research</a>
</p>

## Performance

Across four prompts, a single client averaged **168.22 tokens/s** with speculative decoding and **36.29 tokens/s** with serial decoding. Both produced the same tokens on every prompt. The biggest gain came on the C++ task, where Glimmer emitted 13.1 tokens per verification round on average, compared with 4.1 for prose.

![Single-client greedy decode on a B70. Speculative decoding reached 325 tokens/s for C++, 255 for a JSON edit, 228 for math and 101 for prose. Serial decoding stayed near 36 tokens/s.](docs/assets/arclight-decode.png)

The [HTTP benchmark](docs/benchmarks/track4-opt5-http.json) used greedy decoding, Meta INT4 QAT, the DBlaze-P8 drafter, Q4 global KV and suffix copy. Each prompt ran once per setting. The rates above divide total decoded tokens by total decode time, starting at the first text.

<details>
<summary><strong>Concurrent serving</strong> · 220.48 tokens/s across four clients</summary>

![Aggregate greedy throughput was 168.22, 192.49 and 220.48 tokens/s with one, two and four clients. At temperature 1 the corresponding rates were 129.91, 155.44 and 185.93 tokens/s.](docs/assets/arclight-serving.png)

The [serving test](docs/benchmarks/track4-opt5-http.json) counted tokens across all clients until the last stream finished. One client started with a cold prompt cache. The two- and four-client runs reused cached prompts.

</details>

<details>
<summary><strong>Prefix caching</strong> · 12.92 s to 199 ms for the first text</summary>

![Repeating a 16,384-token prompt reduced time to first text from 12,922 ms to 199 ms. Both responses had identical output tokens.](docs/assets/arclight-cache.png)

In the [prefix cache test](docs/benchmarks/p6-final-serve.md), the model was already loaded. The repeat restored 16,383 tokens and recomputed only the final position. Timing included the HTTP connection.

</details>

<details>
<summary><strong>Context capacity</strong> · 1,048,576 tokens reserved on one GPU</summary>

![One session reserved 1,048,576 tokens at 22.05 GiB peak VRAM. Two sessions reserved 524,288 each at 22.19 GiB. Four reserved 262,144 each at 22.45 GiB.](docs/assets/arclight-context.png)

The [capacity test](docs/benchmarks/p5-longctx-prefix.md) filled all reserved KV memory with the model and drafter resident. Recall tests used 2,884–4,228 tokens. Recall at the full reserved length remains untested.

</details>

## Run Arclight

Build on a B70 host with a C++20 compiler, CMake 3.25 or newer, Ninja and `ocloc`. Without `ocloc`, the build supports host tests and skips `ce-serve`.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Set `CHECKPOINT` to the local Glimmer model directory and `DRAFTER` to a compatible DFlash-2 checkpoint directory. Check that the GPU and port 8000 are free before starting the server.

```bash
build/release/ce-serve --checkpoint "$CHECKPOINT" --drafter "$DRAFTER" \
  --served-model-name glimmer --host 127.0.0.1 --port 8000 \
  --kv q4_g64 --tree-width 23 --suffix-copy --prefix-ram-gb 6
```

In a second terminal, check the server and confirm that it lists `glimmer`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

<details>
<summary><strong>Server options and defaults</strong></summary>

Omit `--drafter` for serial decoding. The default model name is the checkpoint directory basename. The default address is `127.0.0.1:8080`.

| Option | Default | What it controls |
|---|---:|---|
| `--max-concurrent` | 4 | Active requests, from 1 to 8. Each has a separate KV cache. |
| `--max-slot-context` | 262144 | Combined prompt and completion tokens per request, from 4,096 to 1,048,576. |
| `--prefill-chunk` | 512 | Prompt tokens processed between decode steps. Choose 256, 512, 768 or 1024. |

Short prompts use 32-row serial prefill. Speculative decoding handles up to four requests per 32-row pass. A diagnostic live tap uses one serial slot and bypasses prefix caching.

On hosts with an existing systemd unit, use `systemctl status arclight.service` and `journalctl -u arclight.service -f` to inspect it. Start it with `systemctl start arclight.service` if needed. Run only one server on the card. This repository does not install the unit.

</details>

<details>
<summary><strong>Inspect metrics and reproduce the HTTP benchmark</strong></summary>

`GET /v1/decisions` reports active and queued requests and rolling aggregate decode tokens per second. Include `"stream_options": {"include_metrics": true}` in a streaming OpenAI request to get the token hash, acceptance and decode speed in the final event’s `metrics` object.

Run the [benchmark script](scripts/opt5-http.py) on an idle B70. Each command starts its own server and writes JSON to standard output. The script expects `Muse-Glimmer-1.5-30B-INT4` and `DBlaze-P8` under `~/llm/models/muse-glimmer`. Use `--models` to select another parent directory.

```bash
python3 scripts/opt5-http.py --max-concurrent 1 --repeats 1
python3 scripts/opt5-http.py --max-concurrent 4 --repeats 1
```

The first command runs a single-slot control. The second runs the one-, two- and four-client comparisons shown above.

</details>

### Hermes Agent

For the example above, select the custom OpenAI provider with base URL `http://127.0.0.1:8000/v1` and model `glimmer`. Run the Python 3 standard-library suite against the same server.

```bash
curl -fsS http://127.0.0.1:8000/v1/decisions
scripts/hermes-bench.py --base-url http://127.0.0.1:8000/v1 \
  --out-json build/hermes.json --out-md build/hermes.md
```

The suite discovers the model unless given `--model`. It checks streaming tool calls, nullable SDK fields, code and JSON generation, prefix reuse and Anthropic messages. Add `--with-hermes-cli` to run an isolated single-query check when Hermes is installed.

## Architecture at a Glance

### How speculative decoding works

DBlaze-P8 starts from the last token Glimmer emitted, called the **anchor**. It proposes several continuations. Glimmer checks the whole tree in one pass and decides which tokens to emit.

![Example decoding round starting from “The”. Glimmer accepts “sky is blue”, discards the branches “sky looks clear” and “sun feels warm”, and supplies a period as the next anchor.](docs/assets/arclight-speculative-decoding.png)

Arclight keeps the cache entries for the accepted path and discards the other branches. When several tokens match, one read of Glimmer’s weights serves several output tokens. The [optimization guide](docs/research/optimization-tracks-explainer.md) explains how this reduces memory traffic.

### Engine components

| Component | Implementation |
|---|---|
| [GPU backend](docs/benchmarks/p0-roofline.md) | Direct Level Zero on Battlemage BMG-G31 with 32 GB GDDR6. Measured throughput reached 279.2 TOPS on INT8 XMX and 540.9 GB/s on GDDR6. |
| [Glimmer 1.5 30B](docs/research/model-muse-glimmer-1.5.md) | 52 dense layers. The 39 local layers use a 2,048-token window and RoPE. The 13 global layers use no positional encoding. |
| [Weight formats](docs/benchmarks/p4-qat-vs-exl3-shootout.md) | Arclight preserves Meta’s original INT4 QAT codes at 4.125 bits per weight. EXL3 supports 2.5–6.0 bits per weight with per-tensor decoding. |
| [Speculative decoding](docs/benchmarks/p4-speculative.md) | DFlash-2 supports the stock Meta drafter and DBlaze-P8, adaptive suffix copying and Zero Entropy Speculation. |
| [Long context](docs/benchmarks/p5-longctx-prefix.md) | Rotated `Q4_g64` global KV, independent session caches and BLAKE3-verified prefix snapshots in host RAM or on NVMe. |
| [Diagnostics](#diagnostic-build) | The diagnostic build supports first-fault localization, BF16 comparisons and live streaming. The release build compiles out telemetry. |

<details>
<summary><strong>Kernel, model and quantization details</strong></summary>

- **Runtime.** Arclight loads `libze_loader.so.1` with `dlopen`. The B70 uses [loader 1.34.0](docs/research/level-zero-loader-audit.md) with `intel-compute-runtime 26.44.40734.8`. The build compiles OpenCL C 3.0 with `ocloc -device bmg_g31` and generates raw `.zebin` kernels with oneDNN nGEN. Production kernels must pass a zero-spill check.
- **Model.** The text model uses a hidden size of 6,656, an intermediate size of 19,968 and 16:1 grouped-query attention with 32 query heads, two KV heads and 128 channels per head. It uses sigmoid attention gating, three RMSNorm variants, an untied 202,048-token vocabulary and a final logit softcap of 20.
- **INT4 QAT.** The `FRAC_Q4_256` kernel converts codes with `q ^ 8` and fuses `dpas.s8.s4` with the BF16 group-sum correction `(o+8)·s·rs_bf16`.
- **EXL3.** The `mul1`, `mcg` and `3INST` paths share the INT8 XMX backend. FITQ remains deferred behind `ILinearKernel` pending a trusted first-party converter.
- **Diagnostics.** Three-run A/B/C comparisons localize the first fault. Autobrane checks drift against frozen BF16 references. Non-blocking BCS DMA streams `ITAP` and `ITOK` records.

</details>

## Diagnostic build

```bash
cmake --preset diagnostic
cmake --build --preset diagnostic
ctest --preset diagnostic --output-on-failure
```

## Status

**Phases 0–6 are implemented.** The [Phase 6 serving report](docs/benchmarks/p6-final-serve.md) covers all nine HTTP routes, model unload and reload, and production isolation on B70.

| Phase | Milestone |
|---|---|
| 0 | [Level Zero bring-up and hardware measurements](docs/benchmarks/p0-roofline.md) |
| 1 | Checkpoint loaders, CPU reference implementations, tokenizer and chat template |
| 2 | [INT4 QAT and EXL3 linear kernels](docs/benchmarks/p2-linear-kernels.md) |
| 3 | [Glimmer forward pass](docs/benchmarks/p3-runner.md) and [quality checks](docs/benchmarks/p3-quality-shootout.md) |
| 4 | [Graphs and attention](docs/benchmarks/p4-graphs-dpas-attn.md), [DFlash-2 and suffix copy](docs/benchmarks/p4-speculative.md) |
| 5 | [Long context and prefix caching](docs/benchmarks/p5-longctx-prefix.md) |
| 6 | [OpenAI and Anthropic serving, live diagnostics and BF16 comparison](docs/benchmarks/p6-final-serve.md) |

## Documentation & Research

[Architecture specification](docs/ARCHITECTURE.md) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md) · [Agent guide](AGENTS.md)

- [How Arclight optimizes inference on the B70](docs/research/optimization-tracks-explainer.md)
- [Optimization measurements and verification results](docs/benchmarks/optimization-findings-ledger.md)
- [Hermes and Pi agent stress tests](docs/benchmarks/agent-harness-stress.md)

<details>
<summary><strong>Hardware, model and inference research</strong></summary>

- [B70 inference experiments from 41 arXiv papers and five new hypotheses](docs/research/arxiv-inference-frontier-2026.md)
- [Intel Arc Pro B70 Hardware & SSH Recon](docs/research/hardware-intel-b70.md)
- [Level Zero Loader Audit (`v1.34.0` vs `v1.37.0`)](docs/research/level-zero-loader-audit.md)
- [Muse Glimmer 1.5 Architecture & Budgets](docs/research/model-muse-glimmer-1.5.md)
- [B-Line Engine, Meta INT4 QAT & DBlaze-P8 Deep-Dive](docs/research/inspiration-b-line.md)
- [Speculative Drafters Survey (arXiv & SOTA vs DFlash-2)](docs/research/speculative-drafters.md)
- [TensorFold Architecture Deep-Dive](docs/research/inspiration-tensorfold.md)
- [MLTQ Bespoke Inference Repos Analysis](docs/research/inspiration-mltq-repos.md)
- [EXL3 & FITQ (V1/V2) Quantization + Xe2 Mapping](docs/research/quantization-exl3-fitq.md)
- [An fMRI for LLMs — Observability & Drift Design](docs/research/fmri-for-llms.md)

</details>
