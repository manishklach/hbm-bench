# Sharing a prefix across twelve H200 sessions

At 4,096 initial tokens, sharing raised full-prefix hits on returns from 11/48 to 19/48 and mean prior tokens saved from 1,312 to 4,379. Every shared return reused some KV, and 37/48 reused at least one block last touched by another session. Median resumed TTFT fell from 9.533 to 1.442 ms.

One Runpod H200 in US-NC-1 used 2 MiB GPU and 4 MiB pinned host retention, 256-token blocks and the seeded two-layer agent decoder. Twelve sessions each issue one initial request and four returns. Every request appends 256 fresh session-specific tokens. Within each matched pair, return order, fresh input and cache budgets are identical. Shared sessions have identical starting prefix tokens. Private sessions have independent prefixes. Each arm starts with empty retained tiers and runs once after a full-recomputation reference. Arm order alternates across lengths.

Full hit means all eligible prior blocks are reusable, including the evolving session history on returns. Any reuse includes partial hits. Cross-session hits require at least one reused block last touched by another session, determined by replaying the retained tier lists outside timing. Saved tokens count the complete reused history and can exceed the initial prefix length. The cross-session tokens column counts only blocks with that provenance. TTFT includes host lookup, restore, suffix recomputation, fresh input and greedy token delivery. Timings cover one synthetic trace per arm on one placement.

| Phase | Prefix | Layout | Full hits | Any reuse | Cross-session hits | Tokens saved/turn | Cross-session tokens/turn | Median TTFT ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| initial | 512 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 1.347 |
| return | 512 | private | 26/48 | 26/48 | 0/48 | 677.3 | 0.0 | 0.649 |
| initial | 512 | shared | 11/12 | 11/12 | 11/12 | 469.3 | 469.3 | 0.466 |
| return | 512 | shared | 32/48 | 48/48 | 37/48 | 960.0 | 394.7 | 0.521 |
| initial | 1024 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 2.204 |
| return | 1024 | private | 20/48 | 26/48 | 0/48 | 842.7 | 0.0 | 2.585 |
| initial | 1024 | shared | 11/12 | 11/12 | 11/12 | 938.7 | 938.7 | 0.473 |
| return | 1024 | shared | 28/48 | 48/48 | 37/48 | 1445.3 | 789.3 | 0.560 |
| initial | 2048 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 3.976 |
| return | 2048 | private | 17/48 | 19/48 | 0/48 | 1040.0 | 0.0 | 4.516 |
| initial | 2048 | shared | 11/12 | 11/12 | 11/12 | 1877.3 | 1877.3 | 0.569 |
| return | 2048 | shared | 26/48 | 48/48 | 37/48 | 2448.0 | 1578.7 | 0.714 |
| initial | 4096 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 8.719 |
| return | 4096 | private | 11/48 | 17/48 | 0/48 | 1312.0 | 0.0 | 9.533 |
| initial | 4096 | shared | 11/12 | 11/12 | 11/12 | 3754.7 | 3754.7 | 0.792 |
| return | 4096 | shared | 19/48 | 48/48 | 37/48 | 4378.7 | 3157.3 | 1.442 |

The independent cache replay checks all 480 observations, the paired trace schedules and private suffixes, the recorded reference token for each event and all three acquisition hashes. Run python agent_cache/verify_shared.py from the repository root.

[Raw per-request report](report.json) · [Acquisition hashes](hashes.txt) · [Benchmark](../../agent_cache/shared_prefix.py)
