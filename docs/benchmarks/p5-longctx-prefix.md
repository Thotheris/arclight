# Arclight · Phase 5 on the Intel Arc Pro B70

Meta INT4 QAT and DBlaze-P8 stayed resident for all three capacity tests. All 64 prefix hits and all seven pooled requests reproduced their standalone predictions. The [JSON receipt](p5-longctx-prefix.json) includes individual measurements, input and output hashes, module hashes and reproduction commands.

## Prefix TTFT

| Prompt tokens | Shared tokens | Cold ms | RAM ms | RAM speedup | NVMe ms | NVMe speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 16,128 | 12,693.3 | 362.9 | 34.98× | 800.5 | 15.86× |
| 32,768 | 32,512 | 33,792.8 | 512.1 | 65.99× | 1,193.0 | 28.33× |
| 45,056 | 44,800 | 54,169.6 | 602.3 | 89.94× | 1,270.5 | 42.64× |

RAM exceeded 25× at all three lengths. NVMe fell short at 16K, where restoring the snapshot took 512.8 ms and evaluating the suffix took 287.7 ms.

Each timing covers one prefill through the first greedy prediction, with Q4_g64 global KV and a 256-token suffix. The cold run disabled caching. A separate prompt primed the shared prefix. Warm runs used read-only lookup, so TTFT includes restore and live computation and excludes writing another snapshot. NVMe reads include integrity verification and promotion to RAM. The host mounts `/tmp` on tmpfs, so the spill directory pointed to its NVMe-backed home volume. Files were synced and evicted with `POSIX_FADV_DONTNEED` before lookup. Process I/O counters confirmed storage reads.

## Capacity and recall

| Simultaneous reservations | Pool KV bytes | After filling KV GiB | Peak GiB | Exact recall and output |
|---:|---:|---:|---:|---:|
| 1 × 1,048,576 | 4,008,935,424 | 20.983 | 22.048 | 1/1 |
| 2 × 524,288 | 4,092,002,304 | 21.062 | 22.191 | 2/2 |
| 4 × 262,144 | 4,258,136,064 | 21.191 | 22.450 | 4/4 |

Each topology ran in a fresh process. Sysman sampled device-wide VRAM, including weights, scratch, the private baseline cache and pooled slots. The pool column counts physical KV payload only. A Level Zero fill wrote every byte of all 52 layers in each slot before the residency reading. Logical lengths remained zero until prefill. Prompts used 2,884–4,228 tokens, with a unique answer more than 2,080 tokens before the end. These tests qualify allocation and interleaved decoding. They do not establish recall at the maximum reserved lengths.

All seven completions began with the correct word. Four emitted that word as the first token. Three started with Markdown bold markers. The receipt includes decoded answers and first-token results.

One runner rotated through resident slots at speculative round boundaries. In the two-slot test, B moved to host RAM while A decoded. Reloading B reproduced every KV byte, layer length and retention boundary. The four-slot test rejected a fifth allocation on the byte budget with a logical slot still available.

## Exactness and isolation

The 16 parity cases covered 96 and 2,336 tokens, BF16 and Q4_g64 global KV, serial and speculative runners, and greedy and seeded T=1 sampling. Each tested a repeat and a changed suffix from both tiers. The repeat restored all but the final token. The longer partial hits restored 2,304 tokens across the local ring wrap. All 64 hits and 16 insertion runs matched generated IDs, top-64 predictions and every FP32 boundary logit. Serial and speculative hashes also agreed on all 16 distinct input, KV and temperature combinations. All six benchmark hits matched.

Release and diagnostic each passed 12/12 local tests and 17/17 B70 tests without compiler warnings. All 21 embedded zebins matched across presets. Production kernels reported 0 B spill. The planted control reported 5,056 B. The live DBlaze-P8 snapshot test reproduced hidden states and proposal trees at 300 and 2,300 tokens. The production allocation and dispatch traces matched byte for byte, and diagnostic capture capacity stayed at zero.
