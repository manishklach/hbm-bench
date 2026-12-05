# H200 shared and private prefixes across six cache budgets

Twelve synthetic sessions ran on one Runpod H200 in US-NC-1. Each layout at each prefix length contains twelve initial requests and 48 returning turns. All 48 cells used the same frozen decoder, paired request schedules and fresh suffixes. The benchmark alternates layout order by length and runs each budget once. TTFT includes host lookup, restoration, recomputation and greedy-token delivery. The budgets constrain retained KV between requests.

Each paired column reads **private / shared**. Counts use 48 returning turns per layout. A full hit reuses the entire prior session history. Any reuse includes partial hits. A cross-session hit reuses a block last touched by another session. Saved tokens include both earlier turns and the starting prefix.

| GPU / host MiB (JSON) | Initial tokens | Full hits / 48 | Any reuse / 48 | Cross-session hits / 48 | Mean tokens saved per return | Median resumed TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| [0 / 0](blocks-0-0/report.json) | 512 | 0 / 0 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 2.507 / 2.459 |
| [0 / 0](blocks-0-0/report.json) | 1024 | 0 / 0 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 3.402 / 3.420 |
| [0 / 0](blocks-0-0/report.json) | 2048 | 0 / 0 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 5.547 / 5.552 |
| [0 / 0](blocks-0-0/report.json) | 4096 | 0 / 0 | 0 / 0 | 0 / 0 | 0.0 / 0.0 | 10.240 / 10.179 |
| [2 / 0](blocks-8-0/report.json) | 512 | 14 / 17 | 18 / 48 | 0 / 37 | 405.3 / 773.3 | 1.855 / 0.924 |
| [2 / 0](blocks-8-0/report.json) | 1024 | 11 / 15 | 16 / 48 | 0 / 37 | 485.3 / 1253.3 | 3.141 / 1.184 |
| [2 / 0](blocks-8-0/report.json) | 2048 | 0 / 0 | 11 / 48 | 0 / 37 | 469.3 / 2048.0 | 5.068 / 1.768 |
| [2 / 0](blocks-8-0/report.json) | 4096 | 0 / 0 | 11 / 48 | 0 / 37 | 469.3 / 2048.0 | 9.804 / 6.612 |
| [2 / 4](blocks-8-16/report.json) | 512 | 26 / 32 | 26 / 48 | 0 / 37 | 677.3 / 960.0 | 0.586 / 0.534 |
| [2 / 4](blocks-8-16/report.json) | 1024 | 20 / 28 | 26 / 48 | 0 / 37 | 842.7 / 1445.3 | 2.566 / 0.580 |
| [2 / 4](blocks-8-16/report.json) | 2048 | 17 / 26 | 19 / 48 | 0 / 37 | 1040.0 / 2448.0 | 4.665 / 0.654 |
| [2 / 4](blocks-8-16/report.json) | 4096 | 11 / 19 | 17 / 48 | 0 / 37 | 1312.0 / 4378.7 | 9.289 / 1.436 |
| [2 / 16](blocks-8-64/report.json) | 512 | 48 / 48 | 48 / 48 | 0 / 37 | 1152.0 / 1152.0 | 0.540 / 0.516 |
| [2 / 16](blocks-8-64/report.json) | 1024 | 42 / 48 | 42 / 48 | 0 / 37 | 1466.7 / 1664.0 | 0.575 / 0.545 |
| [2 / 16](blocks-8-64/report.json) | 2048 | 26 / 48 | 26 / 48 | 0 / 37 | 1509.3 / 2688.0 | 0.708 / 0.609 |
| [2 / 16](blocks-8-64/report.json) | 4096 | 22 / 48 | 26 / 48 | 0 / 37 | 2522.7 / 4736.0 | 3.702 / 0.851 |
| [8 / 4](blocks-32-16/report.json) | 512 | 39 / 48 | 42 / 48 | 0 / 37 | 986.7 / 1152.0 | 0.523 / 0.502 |
| [8 / 4](blocks-32-16/report.json) | 1024 | 26 / 47 | 26 / 48 | 0 / 37 | 954.7 / 1658.7 | 0.557 / 0.531 |
| [8 / 4](blocks-32-16/report.json) | 2048 | 26 / 42 | 26 / 48 | 0 / 37 | 1509.3 / 2618.7 | 0.701 / 0.591 |
| [8 / 4](blocks-32-16/report.json) | 4096 | 17 / 39 | 22 / 48 | 0 / 37 | 1957.3 / 4640.0 | 9.191 / 0.783 |
| [32 / 32](blocks-128-128/report.json) | 512 | 48 / 48 | 48 / 48 | 0 / 37 | 1152.0 / 1152.0 | 0.494 / 0.489 |
| [32 / 32](blocks-128-128/report.json) | 1024 | 48 / 48 | 48 / 48 | 0 / 37 | 1664.0 / 1664.0 | 0.532 / 0.520 |
| [32 / 32](blocks-128-128/report.json) | 2048 | 48 / 48 | 48 / 48 | 0 / 37 | 2688.0 / 2688.0 | 0.596 / 0.576 |
| [32 / 32](blocks-128-128/report.json) | 4096 | 48 / 48 | 48 / 48 | 0 / 37 | 4736.0 / 4736.0 | 0.875 / 0.757 |

Each budget report has an on-pod SHA-256 inventory. The verifier reconstructs both tier lists and last-session attribution, checks all 2,880 request records against the expected trace, and checks each greedy token against its recorded uncached reference. Example replay for 2 MiB GPU and 4 MiB host (256 KiB blocks):

~~~sh
python agent_cache/verify_shared.py --sweep-budget 8 16
~~~

TTFT is descriptive for one placement and one execution per cell. The no-retention control can have timing variation even though neither layout saves any KV.
