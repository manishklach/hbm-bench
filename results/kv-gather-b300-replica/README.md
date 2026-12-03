# Frozen KV gather on two B300 SXM6 ACs and two H200s

Runpod placed the second B300 in EUR-IS-1 and the first in US-WA-2. Both B300s used native sm_103 and acquisition revision 4712cef. Kernel and protocol hashes match across all four runs. Each allocation reported driver 595.112.07. The new run completed 16 warm-ups and 128 measured launches, checking dense FP16 output against the logical CPU reference on every launch.

The table gives median ns per gathered KV row over eight launches, FP16 / dequantizing INT4. Speedup divides matched FP16 time by INT4 time before rounding.

| Batch | Tokens/block | Layout | H200 #1 FP16 / INT4 | H200 #2 FP16 / INT4 | B300 #1 FP16 / INT4 | B300 #2 FP16 / INT4 | Second B300 speedup |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 8 | contiguous | 0.936 / 0.932 | 0.991 / 0.922 | 0.875 / 0.939 | 1.234 / 1.285 | 0.960x |
| 32 | 8 | scattered | 0.934 / 1.007 | 0.927 / 0.927 | 0.940 / 0.922 | 1.216 / 1.236 | 0.983x |
| 32 | 4096 | contiguous | 0.945 / 0.952 | 0.966 / 0.928 | 0.875 / 0.942 | 1.229 / 1.204 | 1.021x |
| 32 | 4096 | scattered | 0.932 / 0.936 | 0.922 / 0.929 | 0.936 / 0.923 | 1.265 / 1.218 | 1.038x |
| 128 | 8 | contiguous | 0.779 / 0.708 | 0.803 / 0.719 | 0.609 / 0.609 | 0.642 / 0.664 | 0.966x |
| 128 | 8 | scattered | 0.788 / 0.707 | 0.811 / 0.720 | 0.609 / 0.609 | 0.680 / 0.708 | 0.961x |
| 128 | 4096 | contiguous | 0.713 / 0.689 | 0.721 / 0.693 | 0.609 / 0.609 | 0.676 / 0.665 | 1.017x |
| 128 | 4096 | scattered | 0.712 / 0.691 | 0.725 / 0.694 | 0.610 / 0.609 | 0.655 / 0.656 | 0.998x |

Batch 128 on the first B300 gave FP16/INT4 ratios of 1.000-1.002. On the second B300 these ranged from 0.961 to 1.017. The near-identical medians did not fully reproduce, but all four eight-launch ranges overlapped within each pair and neither B300 showed the consistent H200 INT4 advantage. The frozen protocol defines no formal equivalence margin. At batch 32 the second B300 favored FP16 on both small-block medians and INT4 on both large-block medians. Every second-B300 cell had a higher absolute median than its first-B300 counterpart. These timings alone do not identify why the placements differ.

[New raw bundle](evidence/) | [Repeat ranges](summary.json) | [First B300](../kv-gather-b300/evidence/) | [H200 #1](../kv-gather/evidence/) | [H200 #2](../kv-gather-replica/evidence/) | [Protocol](../../kv_gather/PROTOCOL.md). Replay using python kv_gather/verify.py results/kv-gather-b300-replica/evidence.
