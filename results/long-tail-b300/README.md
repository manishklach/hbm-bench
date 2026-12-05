# Long 4K resumed TTFT trial on B300 SXM6 AC and H200

One B300 SXM6 AC in Runpod US-WA-2 replayed the H200 trial with identical benchmark source hashes and PyTorch build. Each layout used 256 sessions with four returns per session, a 4,096-token initial prefix, 2 MiB of GPU KV and 4 MiB of pinned host KV. Both arms start with empty retained tiers and the private arm runs first. All 2,560 paired request records agreed on schedule and cache allocation. Each device checked its greedy tokens against its own uncached reference.

| Layout | Hit class | Returns | Sessions | H200 p50 / p95 / p99 ms | B300 p50 / p95 / p99 ms |
|---|---|---:|---:|---:|---:|
| Private | all | 1024 | 256 | 8.863 / 10.180 / 10.227 | 10.425 / 11.761 / 11.939 |
| Private | full | 3 | 3 | 0.843 / 0.892 / 0.892 | 0.962 / 0.979 / 0.979 |
| Private | partial | 14 | 14 | 8.378 / 9.135 / 9.135 | 9.403 / 10.472 / 10.472 |
| Private | miss | 1007 | 256 | 8.960 / 10.181 / 10.227 | 10.458 / 11.768 / 11.939 |
| Shared | all | 1024 | 256 | 1.991 / 3.339 / 3.354 | 2.282 / 3.723 / 3.849 |
| Shared | full | 31 | 28 | 0.767 / 0.840 / 0.841 | 0.864 / 0.988 / 0.994 |
| Shared | partial | 993 | 256 | 2.049 / 3.340 / 3.354 | 2.425 / 3.724 / 3.850 |
| Shared | miss | 0 | 0 | — | — |

The nearest-rank overall p99 is observation 1,014 of 1,024. Partial reuse dominated shared returns (993/1,024); private prefixes had 1,007 complete misses. B300 private-to-shared p99 fell by 8.090 ms, versus 6.873 ms on H200. For sparse private full and partial classes the empirical p99 is their maximum. TTFT includes host lookup, restoration, computation and greedy token delivery. Each device contributed one placement and one run per arm.

[B300 raw JSON](report.json) · [Acquisition hashes](hashes.txt) · [H200 raw JSON](../long-tail-h200/report.json) · [Paired verifier](../../agent_cache/compare_long_tail.py)

Run python agent_cache/compare_long_tail.py from the repository root to verify both archives and reproduce the table.
