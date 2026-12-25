# Arclight Autonomous Engineering Guide (`AGENTS.md`)

Arclight is maintained autonomously for a single primary GPU (**Intel Arc Pro B70 / BMG-G31** on `<user>@<b70-host>`) and initial model (**Meta Muse Glimmer 1.5 30B**). Follow these invariants on every change.

## Non-Negotiable Architectural Invariants

1. **Direct Level Zero + `ocloc` + nGEN only on the hot path:**
   - Do not add Python, PyTorch, SYCL/oneAPI runtime libraries, or Vulkan GEMM fallbacks into the core engine.
   - Load `libze_loader.so.1` dynamically via `dlopen` with fail-closed symbol verification.
   - Keep `compute-b70`'s `level-zero-loader 1.34.0` (exact pin of `intel-compute-runtime 26.44.40734.8`); do not chase upstream loader-only bumps without driver changes.
2. **Zero-Cost Production Isolation (`CE_ENABLE_TELEMETRY=0`):**
   - Production decode kernels and command lists must contain **zero** probe arguments, runtime telemetry branches, atomics, timestamps, or listener checks.
   - Any telemetry feature must compile cleanly out in `release` and produce identical kernel binaries/dispatches in `diagnostic` when `TelemetryPlan::Production` is selected.
3. **5-Gate Kernel Contract (Mandatory for Every New/Edited GPU Kernel):**
   - Gate 1: Non-finite class parity (`NaN`, `+Inf`, `-Inf`) vs FP64.
   - Gate 2: Repeatability (5 runs bit-identical) & non-aliasing guard bytes.
   - Gate 3: Edge shapes vs FP64 oracle (or bit-accurate `xe2_dpas.hpp` for DPAS kernels).
   - Gate 4: FP32 accumulation proof (`~2^20` cancellation stress test).
   - Gate 5: BMG-G31 hardware limits (`ocloc` **0 B register spill**, SLM ≤ 128 KiB, explicit `128`/`256` GRF audit).
   - Every gate must retain planted defect controls that fail red.
4. **Muse Glimmer 1.5 Exactness Checklist (Do NOT Conflate):**
   - **3 RMSNorm variants:** scaleless (`embed_norm`, `qk_norm`, `eps=1e-5`), centered `(1+w)` (`input_layernorm` & `pre_feedforward_layernorm` `eps=1e-5`; `post_attention_layernorm` & `post_feedforward_layernorm` **`eps=1e-8`**), and standard `w` (`model.language_model.norm` ONLY, `eps=1e-5`).
   - `qk_scale_factor = 3.87` applies to **Q only** after scaleless QK-norm (`3.87 / sqrt(128) = 0.34206291`).
   - Half-split (`rotate_half` / NeoX) RoPE (`theta=500000.0`) applies **only on the 39 local layers** (`layer % 4 != 3`); the **13 global layers** (`3, 7, ..., 51`) are pure **NoPE** (`theta=0`).
   - Attention output is gated by `sigmoid(gate_proj(input_layernorm(h)))` **before** `o_proj`.
   - Final logits apply `20.0 * tanh((logits * 0.19611613513818404) / 20.0)` in FP32 before sampling/KL/verification.
5. **Quantization Discipline (Meta INT4 QAT `FRAC_Q4_256` + EXL3; FITQ Deferred):**
   - **Meta INT4 QAT (`FRAC_Q4_256`)** is first-class primary for Muse Glimmer 1.5: preserve exact `gs=256` fractional `(q + offset) * scale` via byte-exact `q ^ 8` (`s4`) + unquantized BF16 group sum `rs_bf16` correction — NEVER re-quantize/re-round Meta's QAD codes.
   - **EXL3 (`mul1` default + `mcg`/`3INST`)** is a first-class peer (for 5.0–6.0 bpw high precision & non-QAT models): dispatch per tensor (`trellis` shape, `mul1`/`mcg`/`3INST` markers), never assuming one global bpw.
   - **FITQ** is deferred until a trusted first-party converter exists; never load untrusted third-party `.fitq` checkpoints from unknown uploaders. Reject unknown container versions before GPU allocation.
6. **Speculative Decoding Exactness (`DFlash-2` / `DBlaze-P8` / Wide Tree / ZE / Suffix Copy):**
   - Never use relaxed/lossy verification (no MZE); greedy must match serial `token_sha256` bit-for-bit, and `T > 0` must preserve the exact target distribution.
   - Keep tree-widening temperature (`T_tree`) strictly separate from sampling temperature.
7. **Remote `compute-b70` (`<user>@<b70-host>`) Hygiene:**
   - Never install system packages or alter services on `compute-b70` without explicit user approval.
   - Always check GPU VRAM contention (e.g., whether `xe-serve` is running on `:8000`) before running benchmarks.
   - Never compute peak BW from Level Zero `maxBusWidth` (reports `64` instead of `256` on BMG-G31). Always record measured GPU MHz, power W, temp °C, pooled & median tok/s, and `token_sha256` in benchmark JSON receipts.
8. **Keep Modules Clean:**
   - Do not create monolithic `runtime.cpp` files; keep weights, KV cache, runner, DFlash-2 speculation, suffix lookup, prefix cache, telemetry, and HTTP serving in separate modules.
9. **Local, Remote & Multi-Agent Compute Discipline:**
   - **Never run raw `cmake --build -j$(nproc)` or create throwaway `/tmp/ce-*` / `build/w3-*` directories.** Always build and test locally through `scripts/local-build.sh` (flock-serialized, RAM-capped `-j`, auto-selects `host-release`/`host-diagnostic` when `ninja` is absent). Scope inner edit loops to affected targets (`scripts/local-build.sh build release <target>` + `test release -R <regex>`), reserving full dual-preset `release` + `diagnostic` builds for final verification.
   - **Separate parallel edits from builds:** When fanning out across multiple agents, assign **edit-only** workers with disjoint file ownership and run **one serialized local build/verify pass** afterward. Never let multiple parallel workers compile C++20 concurrently on a shared workstation (prevents 30 GiB RAM / swap OOM crashes).
   - **Cap shared-workspace & rate-limited provider concurrency:** Keep concurrent workers on shared workspaces and rate-limited providers (`opencode-go/*`) to **≤ 2–3 active workers** (avoiding `deltabox` `session busy` lock contention and HTTP `429` retry cascades). Use isolated git worktrees only when parallel branches truly diverge, and prune merged or rejected worktrees promptly (`git worktree remove` + `scripts/local-build.sh prune`).
   - **Serialize and scope `compute-b70` GPU compute:** Always invoke `scripts/remote-b70.sh` (remote `flock` lease + SSH multiplexing + `ocloc` cache). Pass `CE_REMOTE_SYNC=0` on back-to-back `diagnostic` builds after `release`, scope remote `build`/`test` targets during iteration, verify both `arclight-serve` and `xe-serve` via `check-gpu`, and put live `arclight-serve` into zero-VRAM standby (`POST /v1/unload`) before exclusive GPU runs.
