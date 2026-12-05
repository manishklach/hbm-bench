# Long H200 tail trial at 4K and 2/4 MiB

One Runpod H200 in US-CO-1 replayed 256 synthetic sessions per layout, each with one initial request and four measured returns. The starting prefix contains 4,096 tokens. Each turn appends 256 session-specific tokens. The trace order and suffixes match across layouts. All sessions use the same retained tiers (2 MiB GPU and 4 MiB pinned host). Each arm starts empty after an uncached greedy reference pass; the private arm ran first. Initial requests are excluded from the table.

| Layout | Class | Returns | Sessions | p50 ms | p95 ms | p99 ms |
|---|---|---:|---:|---:|---:|---:|
| private | all | 1024 | 256 | 8.863 | 10.180 | 10.227 |
| private | full | 3 | 3 | 0.843 | 0.892 | 0.892 |
| private | partial | 14 | 14 | 8.378 | 9.135 | 9.135 |
| private | miss | 1007 | 256 | 8.960 | 10.181 | 10.227 |
| shared | all | 1024 | 256 | 1.991 | 3.339 | 3.354 |
| shared | full | 31 | 28 | 0.767 | 0.840 | 0.841 |
| shared | partial | 993 | 256 | 2.049 | 3.340 | 3.354 |
| shared | miss | 0 | 0 | — | — | — |

Paired session-bootstrap 95% interval for private minus shared overall p99: 6.854 to 7.004 ms.

Nearest rank selects the 512th, 973rd and 1,014th ordered returns out of 1,024 for overall p50/p95/p99. Sessions counts are unique within class and can overlap. All 1,024 shared returns found some reusable prefix. Three private full hits and fourteen private partial hits make their empirical p99 the observed maximum. The overall arms meet the requested sample counts; class-specific sample sizes vary. The interval resamples matched session IDs 2,000 times with all four turns together and conditions on this recorded trace. Shared cache state couples sessions. It does not capture timing variation across placements or repeated runs.

The independent verifier checks the four acquisition digests, matching schedules and fresh suffixes, both tier lists, request counts and all 2,560 greedy outputs against their recorded reference tokens. TTFT includes lookup, restoration, recomputation and host delivery of the greedy token, excluding tool wait and post-token cache maintenance.

[Per-request JSON](report.json) · [Acquisition hashes](hashes.txt) · [Verifier](../../agent_cache/verify_long_tail.py)

Replay from the repository root with python agent_cache/verify_long_tail.py.
