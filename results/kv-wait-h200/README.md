# H200 KV restore across shorter tool waits

One H200 SXM in US-NC-1 resumed the same seeded 32K FP16 prefix from a contiguous 4 GiB cache. Each cell reports six-trial medians. TTFT starts at actual tool readiness and ends when the greedy token reaches the host. Bandwidth measures pinned host-to-device payload using CUDA events. The resident condition has no transfer.

| Nominal wait ms (raw report) | Resident TTFT ms | On-demand TTFT ms | Prefetch TTFT ms | On-demand GB/s | Prefetch GB/s |
|---:|---:|---:|---:|---:|---:|
| [0](wait-0.json) | 8.435 | 86.203 | 86.149 | 55.182 | 55.183 |
| [40](wait-40.json) | 8.461 | 86.248 | 46.178 | 55.155 | 55.156 |
| [65](wait-65.json) | 8.466 | 86.273 | 21.274 | 55.140 | 55.095 |
| [75](wait-75.json) | 8.493 | 86.308 | 11.311 | 55.118 | 55.090 |
| [79](wait-79.json) | 8.510 | 86.133 | 8.510 | 55.231 | 55.197 |
| [85](wait-85.json) | 8.447 | 86.311 | 8.479 | 55.126 | 55.134 |
| [100](wait-100.json) | 8.461 | 86.332 | 8.480 | 55.102 | 55.125 |
| [125](wait-125.json) | 8.468 | 86.252 | 8.479 | 55.162 | 55.128 |

At 75 ms the prefetch median still exceeded resident by 2.818 ms. At 79 ms both rounded to 8.510 ms. The observed transition is consistent with a roughly 78 ms restore on this placement. Each wait ran as a single block, and the six repeats measure within-allocation variation.

All 144 trials matched the full cache bitwise and produced token 2648. The acquisition manifest covers all eight reports, device metadata and both benchmark source files. The two parent-relative source entries refer to bench.py and wait_sweep.py in kv_swap/ in this repository.

[Protocol and replay](../../kv_swap/README.md#shorter-tool-waits) · [SHA-256 manifest](sha256.txt) · [Device](device.csv)
