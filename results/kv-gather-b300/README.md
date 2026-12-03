# Frozen KV gather on B300 SXM6 AC versus two H200s

One Runpod B300 SXM6 AC in US-WA-2 ran the frozen protocol. The runner recorded native sm_103 compilation. The benchmark and protocol SHA-256 hashes match both H200 bundles, which used sm_90. All three report driver 595.112.07. The B300 completed 16 warm-ups and 128 separately timed launches and checked each dense FP16 output bit against the logical CPU reference.

Times below are median ns per gathered KV row over eight launches. Each pair is FP16 / dequantizing INT4. Speedup divides the FP16 median by the INT4 median before rounding.

| Batch | Block tokens | Layout | H200 #1 FP16 / INT4 | H200 #2 FP16 / INT4 | B300 FP16 / INT4 | B300 speedup |
|---:|---:|---|---:|---:|---:|---:|
| 32 | 8 | contiguous | 0.936 / 0.932 | 0.991 / 0.922 | 0.875 / 0.939 | 0.931x |
| 32 | 8 | scattered | 0.934 / 1.007 | 0.927 / 0.927 | 0.940 / 0.922 | 1.020x |
| 32 | 4096 | contiguous | 0.945 / 0.952 | 0.966 / 0.928 | 0.875 / 0.942 | 0.928x |
| 32 | 4096 | scattered | 0.932 / 0.936 | 0.922 / 0.929 | 0.936 / 0.923 | 1.014x |
| 128 | 8 | contiguous | 0.779 / 0.708 | 0.803 / 0.719 | 0.609 / 0.609 | 1.000x |
| 128 | 8 | scattered | 0.788 / 0.707 | 0.811 / 0.720 | 0.609 / 0.609 | 1.000x |
| 128 | 4096 | contiguous | 0.713 / 0.689 | 0.721 / 0.693 | 0.609 / 0.609 | 1.000x |
| 128 | 4096 | scattered | 0.712 / 0.691 | 0.725 / 0.694 | 0.610 / 0.609 | 1.002x |

At batch 128 B300 had lower absolute median times than both H200s in every matched condition, but both B300 formats clustered around 0.609 ns/token. The H200 INT4 advantage did not transfer. At batch 32 B300 FP16 had lower medians on contiguous placement, while INT4 had slightly lower medians on scattered placement. These short, fixed-order repeated synthetic gathers include common dense writes. They do not establish the limiting hardware resource or measure decode throughput.

[Raw B300 evidence](evidence/) | [B300 repeat ranges](summary.json) | [H200 #1](../kv-gather/evidence/) | [H200 #2](../kv-gather-replica/evidence/) | [Frozen protocol](../../kv_gather/PROTOCOL.md). Replay with python kv_gather/verify.py results/kv-gather-b300/evidence.
