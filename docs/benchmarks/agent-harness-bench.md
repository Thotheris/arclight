# Arclight dual-harness agent benchmark

`Muse-Glimmer-1.5-30B-INT4` at `http://<b70-host>:8000/v1` · 2026-12-23T06:21:48.146951+00:00

| Task | Harness | Result | Exit | Wall s | Tools | Turns | Prompt | Cached | Output | Last tok/s | Last τ | Evidence |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T1_read_extract | hermes | PASS | 0 | 19.02 | 6 | 6 | 31335 | 24832 | 447 | 137.45 | 10.50 | arclight-742 635 |
| T1_read_extract | pi | PASS | 0 | 3.58 | 3 | 3 | 6200 | 3840 | 274 | 168.09 | 11.50 | arclight-742 635 |
| T2_bugfix_test | hermes | PASS | 0 | 17.02 | 4 | 4 | 20753 | 15104 | 353 | 140.91 | 10.60 | PASS multiply from agent and independent test |
| T2_bugfix_test | pi | PASS | 0 | 4.56 | 4 | 4 | 8499 | 5888 | 384 | 139.67 | 9.60 | PASS multiply from agent and independent test |
| T3_json_patch | hermes | PASS | 0 | 18.53 | 5 | 5 | 26564 | 20224 | 472 | 132.17 | 10.20 | workers=8, timeout_ms=1200, six other keys unchanged |
| T3_json_patch | pi | PASS | 0 | 4.96 | 4 | 5 | 11043 | 8192 | 416 | 153.47 | 10.60 | workers=8, timeout_ms=1200, six other keys unchanged |
| T4_cpp_codegen_run | hermes | PASS | 0 | 17.05 | 2 | 3 | 15302 | 9728 | 359 | 186.49 | 14.00 | agent compiled and tested, independent F(10)=55 and F(20)=6765 |
| T4_cpp_codegen_run | pi | PASS | 0 | 4.79 | 2 | 3 | 6444 | 3840 | 452 | 177.67 | 12.20 | agent compiled and tested, independent F(10)=55 and F(20)=6765 |
| T5_multi_file_search | hermes | PASS | 0 | 16.01 | 1 | 2 | 9813 | 4608 | 162 | 105.93 | 7.88 | lib/io/keys.py cedar-7391 |
| T5_multi_file_search | pi | PASS | 0 | 3.82 | 1 | 2 | 4058 | 1792 | 252 | 114.73 | 7.64 | lib/io/keys.py cedar-7391 |
| T6_concurrent_hermes_and_pi | hermes | PASS | 0 | 20.52 | 4 | 4 | 20824 | 15104 | 378 | 102.52 | 10.00 | PASS delta_a from agent and independent test |
| T6_concurrent_hermes_and_pi | pi | PASS | 0 | 19.88 | 4 | 4 | 8517 | 5888 | 387 | 102.52 | 10.00 | PASS sum_b from agent and independent test |

Prompt totals include cache hits. Turns count model calls. Wall time includes CLI startup. Last decode rates, acceptance and token hashes are server snapshots at process exit. Concurrent snapshots can reflect either client.

Pi ran with `--no-extensions --no-mcp --no-skills --no-prompt-templates --no-themes --no-context-files --no-session --offline --agent-dir <temporary>`. The RPC audit requires zero registered commands and only bash, edit, read and write.

Sampled decode throughput was 134.66 tok/s pooled and 141.80 tok/s median across 45 of 45 requests.

## Concurrent bug fixes

Peak active requests reached 2 (2 including queued). Requests served rose from 85 to 93 and RAM prefix hits from 61 to 67. The final server mean τ was 11.24. Device VRAM usage was 17.66 of 31.89 GiB.
