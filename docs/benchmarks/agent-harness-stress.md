# Arclight dual-harness stress benchmark

`Muse-Glimmer-1.5-30B-INT4` at `http://<b70-host>:8000/v1` · 2026-12-24T07:28:23.052550+00:00

| Harness | Passed | Wall s | Pooled tok/s | Median tok/s | Mean τ | Prefix hits | Peak active | Peak VRAM GiB | Samples/requests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hermes | 15/15 | 309.12 | 124.02 | 135.10 | 9.88 | 70 | 4 | 19.05 | 73/73 |
| pi | 14/15 | 285.13 | 102.95 | 149.63 | 9.71 | 61 | 4 | 19.05 | 62/62 |

Across 30 executions, sampled decode throughput was 101.57 tok/s pooled and 133.76 tok/s median (154/154 requests).

| Task | Harness | Result | Exit | Wall s | Tools | Turns | Prompt | Cached | Output | TTFT ms | Last tok/s | Last τ | Evidence or error |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S01 | hermes | PASS | 0 | 16.50 | 3 | 3 | 16097 | 10235 | 337 | 2234.87 | 120.37 | 8.17 | canary pay.v2 capture DENIED ledger-91 |
| S01 | pi | PASS | 0 | 6.46 | 11 | 3 | 7744 | 4366 | 822 | 962.36 | 143.49 | 9.10 | canary pay.v2 capture DENIED ledger-91 |
| S02 | hermes | PASS | 0 | 19.50 | 8 | 5 | 29348 | 27190 | 990 | 210.95 | 126.77 | 8.81 | unittest + 14 sizes, cursor and mutation checks |
| S02 | pi | PASS | 0 | 10.81 | 8 | 6 | 17717 | 15671 | 1349 | 134.27 | 169.48 | 10.88 | unittest + 14 sizes, cursor and mutation checks |
| S03 | hermes | PASS | 0 | 18.63 | 4 | 5 | 27041 | 25612 | 863 | 313.98 | 128.96 | 8.82 | clean C++20 rebuild + 13 cases including int64 limits |
| S03 | pi | PASS | 0 | 12.17 | 4 | 5 | 13579 | 12044 | 1323 | 139.46 | 97.24 | 6.17 | clean C++20 rebuild + 13 cases including int64 limits |
| S04 | hermes | PASS | 0 | 24.99 | 6 | 7 | 42445 | 39553 | 1488 | 171.42 | 121.24 | 8.63 | v2 exact ordered schema, optional keys and types preserved |
| S04 | pi | PASS | 0 | 26.38 | 5 | 6 | 27269 | 21070 | 2408 | 108.63 | 139.37 | 10.04 | v2 exact ordered schema, optional keys and types preserved |
| S05 | hermes | PASS | 0 | 17.52 | 2 | 3 | 39191 | 30553 | 301 | 3877.91 | 126.22 | 10.29 | 5 correlated timeouts on mint/r42/charge, rollback mint-417 |
| S05 | pi | PASS | 0 | 8.57 | 2 | 3 | 30786 | 22081 | 517 | 3715.58 | 134.05 | 10.25 | 5 correlated timeouts on mint/r42/charge, rollback mint-417 |
| S06 | hermes | PASS | 0 | 18.54 | 7 | 7 | 40771 | 38755 | 847 | 173.24 | 102.41 | 7.04 | observed syntax error, failing assertion and recovery + 55 cases |
| S06 | pi | PASS | 0 | 8.85 | 7 | 7 | 18583 | 17077 | 1050 | 109.01 | 115.50 | 7.31 | observed syntax error, failing assertion and recovery + 55 cases |
| S07 | hermes | PASS | 0 | 18.02 | 4 | 5 | 27245 | 25687 | 921 | 174.49 | 143.94 | 9.87 | original and alternate CSV ledgers agree |
| S07 | pi | PASS | 0 | 21.81 | 3 | 4 | 12478 | 9896 | 2112 | 110.16 | 147.31 | 9.70 | original and alternate CSV ledgers agree |
| S08 | hermes | PASS | 0 | 28.01 | 7 | 8 | 49055 | 46326 | 1692 | 232.28 | 92.48 | 6.40 | public suite + 9 independent redaction cases |
| S08 | pi | FAIL | 0 | 59.35 | 3 | 3 | 6596 | 5962 | 4379 | 111.88 | 71.46 | 4.69 | missing, unsafe or oversized redact.py |
| S09 | hermes | PASS | 0 | 23.03 | 6 | 6 | 35549 | 32899 | 1394 | 237.95 | 106.09 | 7.43 | two databases, exact joins, totals, keys, index and integrity |
| S09 | pi | PASS | 0 | 25.07 | 4 | 5 | 20235 | 16385 | 2749 | 132.55 | 145.45 | 9.82 | two databases, exact joins, totals, keys, index and integrity |
| S10 | hermes | PASS | 0 | 30.98 | 11 | 8 | 56852 | 48631 | 1700 | 2459.89 | 130.02 | 9.40 | clean build, header rebuild and wrong-version rejection |
| S10 | pi | PASS | 0 | 45.07 | 7 | 7 | 30934 | 26117 | 3483 | 103.25 | 105.96 | 7.34 | clean build, header rebuild and wrong-version rejection |
| S11 | hermes | PASS | 0 | 19.13 | 6 | 6 | 33420 | 27092 | 685 | 2177.70 | 95.15 | 6.54 | 15 pricing assertions and shared-helper delegation |
| S11 | pi | PASS | 0 | 4.63 | 3 | 4 | 10047 | 8941 | 580 | 102.23 | 106.05 | 6.64 | 15 pricing assertions and shared-helper delegation |
| S12 | hermes | PASS | 0 | 25.02 | 9 | 7 | 69678 | 63357 | 1049 | 2035.32 | 82.02 | 6.33 | equality regression identified and fixed, pending behavior intact |
| S13 | hermes | PASS | 0 | 13.03 | 2 | 3 | 27033 | 26689 | 250 | 28.57 | 113.56 | 8.50 | CR-8021 east 33 team9 build288 |
| S12 | pi | PASS | 0 | 13.90 | 9 | 6 | 41646 | 35565 | 1154 | 1907.20 | 96.33 | 6.90 | equality regression identified and fixed, pending behavior intact |
| S13 | pi | PASS | 0 | 3.12 | 3 | 3 | 18403 | 17963 | 336 | 14.70 | 116.98 | 7.93 | CR-8021 east 33 team9 build288 |
| S14 | hermes | PASS | 0 | 23.77 | 4 | 3 | 15613 | 14598 | 482 | — | 75.65 | 5.28 | strict JSON, 14 units, 3 files intact |
| S14 | pi | PASS | 0 | 23.19 | 4 | 3 | 6552 | 5877 | 520 | — | 75.65 | 5.28 | strict JSON, 14 units, 3 files intact |
| S15 | hermes | PASS | 0 | 36.21 | 9 | 9 | 52963 | 46073 | 1313 | — | 75.65 | 5.28 | support queue, ties, reopenings and out-of-order generators |
| S15 | pi | PASS | 0 | 38.94 | 5 | 4 | 10604 | 7294 | 1530 | — | 75.65 | 5.28 | returns queue, ties, reopenings and out-of-order generators |

Prompt tokens include cache reads. TTFT comes from the first observed request. Wall time includes CLI startup and counts overlapping clients once per harness. Burst rates, τ and hashes are shared server snapshots. Per-harness rates, mean τ and prefix hits exclude mixed bursts. Device peaks include them.

Pi used `--no-extensions --no-mcp --no-skills --no-prompt-templates --no-themes --no-context-files --no-session --offline --agent-dir <temporary>`. RPC requires zero registered commands and exactly bash, edit, read and write.

S13 hermes first-request TTFT went from 2035.32 ms to 28.57 ms (71.25×).

S13 pi first-request TTFT went from 1907.20 ms to 14.70 ms (129.70×).

## S15 burst of 4 clients

Peak active requests reached 4 (4 including queued). The server finished with 0 active and 0 queued. The burst recorded 17 prefix hits, 19.05 GiB peak VRAM, 2087.71 MHz, 179.23 W and 69.00 °C.
