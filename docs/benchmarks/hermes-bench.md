# Arclight · Hermes Agent compatibility

Model `Muse-Glimmer-1.5-30B-INT4` at `http://<b70-host>:8000/v1` · 2026-12-22T21:24:23.630953+00:00

quant_format `FRAC_Q4_256` · kv_format `q4_g64` · drafter_id `DBlaze-P8` · tree_width `23` · vram_used_bytes `18004185088` · vram_total_bytes `34242297856`

- **PASS** catalog
- **PASS** agent
- **PASS** SDK
- **PASS** C++20
- **PASS** JSON
- **PASS** prefix warm TTFT speedup 7.49×
- **PASS** Anthropic 749 input tokens, read_file
- **PASS** Hermes CLI

| Request | Prompt | Cached | Output | TTFT ms | Decode tok/s | τ |
|---|---:|---:|---:|---:|---:|---:|
| tool call | 937 | 0 | 76 | 764.96 | 180.77 | 10.71 |
| tool result | 1049 | 768 | 38 | 428.40 | 150.71 | 9.25 |
| SDK nulls | 178 | 0 | 34 | 320.86 | 176.59 | 8.25 |
| C++20 | 183 | 0 | 198 | 318.38 | 145.12 | 6.79 |
| JSON edit | 738 | 0 | 147 | 626.88 | 204.85 | 11.23 |
| cold prefix | 3906 | 0 | 82 | 2863.32 | 97.46 | 7.36 |
| warm prefix | 3906 | 3840 | 74 | 382.47 | 82.40 | 6.08 |

Decode throughput was 138.53 tok/s pooled and 150.71 tok/s median.

TTFT starts before HTTP and ends at the first text, reasoning or tool delta. Decode rates and τ (decoded tokens per round) come from server decisions. Missing sensor readings are null in JSON.
