# Six-budget shared-prefix replication on B300 SXM6 AC

One B300 SXM6 AC in Runpod US-WA-2 replayed the H200 benchmark with the same source hashes and PyTorch build. Twelve sessions each made an initial request and four returns. Each pair below reads **private / shared**. Hit counts and mean saved tokens matched on both devices. TTFT is the median from each placement, measured from host lookup through greedy token delivery. Saved tokens include prior turns as well as the initial prefix.

| GPU / host MiB (B300 JSON) | Prefix | Full hits / 48 | Any hits / 48 | Tokens saved / return | H200 TTFT ms | B300 TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| [0 / 0](blocks-0-0/report.json) | 512 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 2.507 / 2.459 | 2.437 / 2.432 |
| [0 / 0](blocks-0-0/report.json) | 1024 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 3.402 / 3.420 | 3.350 / 3.351 |
| [0 / 0](blocks-0-0/report.json) | 2048 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 5.547 / 5.552 | 5.341 / 5.310 |
| [0 / 0](blocks-0-0/report.json) | 4096 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 10.240 / 10.179 | 10.427 / 10.438 |
| [2 / 0](blocks-8-0/report.json) | 512 | 14 / 17 | 18 / 48 | 405.3 / 773.3 | 1.855 / 0.924 | 1.796 / 0.913 |
| [2 / 0](blocks-8-0/report.json) | 1024 | 11 / 15 | 16 / 48 | 485.3 / 1,253.3 | 3.141 / 1.184 | 3.082 / 1.184 |
| [2 / 0](blocks-8-0/report.json) | 2048 | 0 / 0 | 11 / 48 | 469.3 / 2,048.0 | 5.068 / 1.768 | 5.002 / 1.801 |
| [2 / 0](blocks-8-0/report.json) | 4096 | 0 / 0 | 11 / 48 | 469.3 / 2,048.0 | 9.804 / 6.612 | 9.942 / 6.874 |
| [2 / 4](blocks-8-16/report.json) | 512 | 26 / 32 | 26 / 48 | 677.3 / 960.0 | 0.586 / 0.534 | 0.579 / 0.529 |
| [2 / 4](blocks-8-16/report.json) | 1024 | 20 / 28 | 26 / 48 | 842.7 / 1,445.3 | 2.566 / 0.580 | 2.499 / 0.578 |
| [2 / 4](blocks-8-16/report.json) | 2048 | 17 / 26 | 19 / 48 | 1,040.0 / 2,448.0 | 4.665 / 0.654 | 4.535 / 0.666 |
| [2 / 4](blocks-8-16/report.json) | 4096 | 11 / 19 | 17 / 48 | 1,312.0 / 4,378.7 | 9.289 / 1.436 | 9.475 / 1.496 |
| [2 / 16](blocks-8-64/report.json) | 512 | 48 / 48 | 48 / 48 | 1,152.0 / 1,152.0 | 0.540 / 0.516 | 0.549 / 0.517 |
| [2 / 16](blocks-8-64/report.json) | 1024 | 42 / 48 | 42 / 48 | 1,466.7 / 1,664.0 | 0.575 / 0.545 | 0.593 / 0.548 |
| [2 / 16](blocks-8-64/report.json) | 2048 | 26 / 48 | 26 / 48 | 1,509.3 / 2,688.0 | 0.708 / 0.609 | 0.724 / 0.621 |
| [2 / 16](blocks-8-64/report.json) | 4096 | 22 / 48 | 26 / 48 | 2,522.7 / 4,736.0 | 3.702 / 0.851 | 3.866 / 0.883 |
| [8 / 4](blocks-32-16/report.json) | 512 | 39 / 48 | 42 / 48 | 986.7 / 1,152.0 | 0.523 / 0.502 | 0.527 / 0.518 |
| [8 / 4](blocks-32-16/report.json) | 1024 | 26 / 47 | 26 / 48 | 954.7 / 1,658.7 | 0.557 / 0.531 | 0.567 / 0.543 |
| [8 / 4](blocks-32-16/report.json) | 2048 | 26 / 42 | 26 / 48 | 1,509.3 / 2,618.7 | 0.701 / 0.591 | 0.695 / 0.612 |
| [8 / 4](blocks-32-16/report.json) | 4096 | 17 / 39 | 22 / 48 | 1,957.3 / 4,640.0 | 9.191 / 0.783 | 9.371 / 0.823 |
| [32 / 32](blocks-128-128/report.json) | 512 | 48 / 48 | 48 / 48 | 1,152.0 / 1,152.0 | 0.494 / 0.489 | 0.505 / 0.497 |
| [32 / 32](blocks-128-128/report.json) | 1024 | 48 / 48 | 48 / 48 | 1,664.0 / 1,664.0 | 0.532 / 0.520 | 0.546 / 0.532 |
| [32 / 32](blocks-128-128/report.json) | 2048 | 48 / 48 | 48 / 48 | 2,688.0 / 2,688.0 | 0.596 / 0.576 | 0.619 / 0.596 |
| [32 / 32](blocks-128-128/report.json) | 4096 | 48 / 48 | 48 / 48 | 4,736.0 / 4,736.0 | 0.875 / 0.757 | 0.908 / 0.801 |

With a 4K prefix and 2/4 MiB retained on GPU/host, sharing lowered median TTFT from 9.475 to 1.496 ms on B300 and from 9.289 to 1.436 ms on H200. With 2/16 MiB, shared full hits reached 48/48 at every length. The six reports were checked against their acquisition hashes and uncached token references. Independent policy replay checked all 2,880 records per device, and the paired comparison confirmed identical per-turn tier and recomputation counts. Each timing cell is one synthetic trace on one placement.

[H200 reports](../shared-budget-h200/) · [Reproduce the comparison](../../agent_cache/compare_shared_budgets.py)

Run from the repository root with python agent_cache/compare_shared_budgets.py.
