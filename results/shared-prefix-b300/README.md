# Shared agent prefixes on B300 SXM6 AC and H200

One B300 SXM6 AC in US-WA-2 repeated the H200 benchmark with identical source hashes and PyTorch 2.8.0+cu128. Twelve sessions shared 2 MiB of GPU KV and 4 MiB of pinned host retention. Each arm included twelve initial requests and 48 returning turns. All 480 cache outcomes matched across devices, including GPU and host block counts. Each device checked greedy outputs against its own uncached reference.

| Phase | Prefix | Layout | Full hits | Any reuse | Cross-session hits | Tokens saved/turn | Cross-session tokens/turn | B300 TTFT ms | H200 TTFT ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| initial | 512 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 1.345 | 1.347 |
| return | 512 | private | 26/48 | 26/48 | 0/48 | 677.3 | 0.0 | 0.708 | 0.649 |
| initial | 512 | shared | 11/12 | 11/12 | 11/12 | 469.3 | 469.3 | 0.473 | 0.466 |
| return | 512 | shared | 32/48 | 48/48 | 37/48 | 960.0 | 394.7 | 0.534 | 0.521 |
| initial | 1024 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 2.201 | 2.204 |
| return | 1024 | private | 20/48 | 26/48 | 0/48 | 842.7 | 0.0 | 2.493 | 2.585 |
| initial | 1024 | shared | 11/12 | 11/12 | 11/12 | 938.7 | 938.7 | 0.492 | 0.473 |
| return | 1024 | shared | 28/48 | 48/48 | 37/48 | 1445.3 | 789.3 | 0.572 | 0.560 |
| initial | 2048 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 4.037 | 3.976 |
| return | 2048 | private | 17/48 | 19/48 | 0/48 | 1040.0 | 0.0 | 4.557 | 4.516 |
| initial | 2048 | shared | 11/12 | 11/12 | 11/12 | 1877.3 | 1877.3 | 0.557 | 0.569 |
| return | 2048 | shared | 26/48 | 48/48 | 37/48 | 2448.0 | 1578.7 | 0.666 | 0.714 |
| initial | 4096 | private | 0/12 | 0/12 | 0/12 | 0.0 | 0.0 | 8.659 | 8.719 |
| return | 4096 | private | 11/48 | 17/48 | 0/48 | 1312.0 | 0.0 | 9.406 | 9.533 |
| initial | 4096 | shared | 11/12 | 11/12 | 11/12 | 3754.7 | 3754.7 | 0.804 | 0.792 |
| return | 4096 | shared | 19/48 | 48/48 | 37/48 | 4378.7 | 3157.3 | 1.495 | 1.442 |

Hit counts are per phase. Cross-session attribution uses the last session to touch a retained block. Savings include reused session history, and TTFT is the median host-measured time through greedy token delivery. These timings cover one synthetic trace per arm on one placement per GPU.

[B300 JSON](report.json) · [B300 acquisition hashes](hashes.txt) · [H200 JSON](../shared-prefix-h200/report.json)

Replay from the repository root with python agent_cache/verify_shared.py --gpu b300 or --gpu h200.
