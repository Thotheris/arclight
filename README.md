# Arclight

Arclight is a C++20 inference engine for **Intel Arc Pro B70** (Battlemage BMG-G31, 32 GB GDDR6). It serves **Meta Muse Glimmer 1.5 30B** text models with official Meta INT4 QAT or EXL3 weights. The inference path uses Level Zero directly and requires no Python runtime.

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

## Run Arclight

Build on a B70 host with `ocloc` available to produce `ce-serve`. Host-only builds run the CPU tests. Check GPU availability and port ownership before starting a server. Set `CHECKPOINT` and `DRAFTER` to the local target and compatible DFlash-2 checkpoint directories.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
build/release/ce-serve --checkpoint "$CHECKPOINT" --drafter "$DRAFTER" \
  --served-model-name glimmer --host 127.0.0.1 --port 8000 \
  --kv q4_g64 --tree-width 23 --suffix-copy --prefix-ram-gb 6
```

Omit `--drafter` for serial decoding. The model name defaults to the checkpoint directory basename. The server defaults to `127.0.0.1:8080` when host and port are omitted.

The server admits up to `--max-concurrent 4` requests by default (range 1–8). Each request has its own KV cache with a combined prompt and completion limit of `--max-slot-context 262144` tokens (range 4096–1048576). The scheduler interleaves decode with `--prefill-chunk 512` tokens of wide prefill (256, 512, 768 or 1024). Short prompts retain 32-row serial prefill. Speculative decode uses up to four requests per 32-row pass. A diagnostic live tap selects one serial slot and bypasses prefix caching.

`GET /v1/decisions` reports active and queued requests and rolling aggregate decode tokens per second. For per-request token hashes, acceptance and decode speed, send `"stream_options": {"include_metrics": true}` on a streaming OpenAI request. The final JSON event includes a `metrics` object. On an idle B70, run `python3 scripts/opt5-http.py --max-concurrent 1` for the baseline and then `python3 scripts/opt5-http.py --max-concurrent 4` for the concurrent matrix. Each command manages its own server and writes a JSON receipt to stdout.

On hosts with an existing systemd system unit, use `systemctl status arclight.service` and `journalctl -u arclight.service -f` to inspect the managed server. Start it with `systemctl start arclight.service` if needed. Run only one server on the card. This repository does not install the unit.

### Hermes Agent

For the example above, select the custom OpenAI provider with base URL `http://127.0.0.1:8000/v1` and model `glimmer`. Check the loaded model and run the Python 3 standard-library suite against the same server.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/decisions
scripts/hermes-bench.py --base-url http://127.0.0.1:8000/v1 \
  --out-json build/hermes.json --out-md build/hermes.md
```

The suite discovers the model unless given `--model`. It checks streaming tool calls, nullable SDK fields, code and JSON generation, prefix reuse and Anthropic messages. Add `--with-hermes-cli` to run an isolated single-query check when Hermes is installed.

## Architecture at a Glance

- **GPU Backend:** Direct **Level Zero** (`dlopen("libze_loader.so.1")`, matched to `v1.34.0` / `intel-compute-runtime 26.44.40734.8`, zero SYCL/oneAPI/Python runtime) + build-time AOT **OpenCL C 3.0** (`ocloc -device bmg_g31`, 0-spill gated) + build-time **oneDNN nGEN** raw `.zebin` kernels targeting B70's measured **279.2 TOPS INT8 XMX** and **540.9 GB/s GDDR6**.
- **Initial Model Target:** `meta-models/Muse-Glimmer-1.5-30B` (text-only MVP: 52 dense layers, `hidden=6656`, `inter=19968`, 16:1 GQA `32/2×128`, 39× SWA-2048 RoPE + 13× Global NoPE, sigmoid attention gating, 3 distinct RMSNorm variants, `vocab=202048` untied with `20·tanh` softcap).
- **Dual First-Class Quantization Core:**
  - **Official Meta INT4 QAT (`FRAC_Q4_256`, 4.125 bpw — Primary):** Byte-exact `q ^ 8` (`s4`) running on single-launch fused nGEN `dpas.s8.s4` + exact BF16 group-sum `(o+8)·s · rs_bf16` epilogue.
  - **EXL3 (`mul1` INT8 + `mcg`/`3INST` — Peer):** Full `2.5–6.0 bpw` precision ladder (near-BF16 fidelity at `5–6 bpw` & general open-weight model support) on the shared INT8 XMX backbone.
  - **FITQ:** Deferred behind the pluggable `ILinearKernel` interface until a trusted first-party converter is built.
- **Wide-Tree Speculative Decoding & Long Context:** One **DFlash-2** implementation supporting Meta stock and **`DBlaze-P8`** (`W = 15..23+` wide trees, adaptive suffix copy lookup, lossless **Zero Entropy Speculation**), paired with `H_128 · D` rotated `Q4_g64` global KV (`3.69 GiB` @ 1M → `1× 1M`, `2× 512K`, `4× 256K` on 1× B70) and host BLAKE3 prefix caching.
- **fMRI-Inspired Verification & Telemetry:** Compile-out zero-overhead `release` plan, 3-run A/B/C first-fault localization & BF16 quality shootout, frozen BF16 Autobrane drift diagnostics, and non-blocking `BCS`-DMA `ITAP`/`ITOK` streaming.

## Documentation & Research

- [Architecture Specification (v0.2)](docs/ARCHITECTURE.md)
- [Autonomous Implementation Plan (v0.2)](docs/IMPLEMENTATION_PLAN.md)
- [Autonomous Agent Guide](AGENTS.md)
- Research Reports:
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

## Diagnostic build

```bash
cmake --preset diagnostic
cmake --build --preset diagnostic
ctest --preset diagnostic --output-on-failure
```
