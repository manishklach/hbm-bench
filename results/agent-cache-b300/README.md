# Agentic KV cache replay on B300 SXM6 AC and H200

One B300 SXM6 AC in US-WA-2 replayed the archived H200 workload using the identical source digest and PyTorch build. Each of the six retained GPU/host cache budgets ran once for four sessions (16 returning turns) and twelve sessions (48 returning turns). A full hit can include blocks in pinned host memory. A GPU-ready hit requires the entire prior prefix on the device.

| Sessions | GPU / host MiB | Full hits | GPU-ready hits | Prior tokens recomputed | H200 TTFT ms | B300 TTFT ms |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 / 0 | 0/16 | 0/16 | 22,528 | 2.799 | 2.511 |
| 4 | 2 / 0 | 4/16 | 4/16 | 14,592 | 2.193 | 2.070 |
| 4 | 2 / 4 | 13/16 | 4/16 | 1,536 | 0.788 | 0.561 |
| 4 | 2 / 16 | 16/16 | 4/16 | 0 | 0.567 | 0.542 |
| 4 | 8 / 4 | 16/16 | 16/16 | 0 | 0.652 | 0.519 |
| 4 | 32 / 32 | 16/16 | 16/16 | 0 | 0.511 | 0.484 |
| 12 | 0 / 0 | 0/48 | 0/48 | 75,776 | 3.489 | 2.733 |
| 12 | 2 / 0 | 4/48 | 4/48 | 64,256 | 3.142 | 2.526 |
| 12 | 2 / 4 | 14/48 | 4/48 | 48,896 | 2.491 | 2.104 |
| 12 | 2 / 16 | 36/48 | 4/48 | 15,104 | 0.788 | 0.656 |
| 12 | 8 / 4 | 25/48 | 20/48 | 37,120 | 0.815 | 0.648 |
| 12 | 32 / 32 | 48/48 | 48/48 | 0 | 0.550 | 0.521 |

Every returning turn on the two GPUs had identical cache accounting. Each GPU checked its greedy tokens against its own full-recomputation reference. Median resumed TTFT includes host lookup, copy, recomputation and fresh-token processing. Differences describe two individual placements running a small seeded decoder.

[B300 raw JSON](report.json) · [B300 acquisition hashes](hashes.txt) · [Device and driver](device.csv) · [H200 raw JSON](../agent-cache-h200/report.json)

Replay both reports and reproduce the table from the repository root with python agent_cache/compare.py.
