# Balanced B300 SXM6 AC KV-gather diagnostic

One Runpod B300 in EUR-IS-1 executed the frozen gather kernels on the original requests and layouts. Both formats were resident. Each batch/block/layout cell had one warm-up round and eight measured rounds. FP16-first and INT4-first alternated; single-first and grouped-first rotated in two-round blocks. A grouped event window contains 256 consecutive launches with the same input and output. Destination poisoning, bracket sensor reads, synchronization after the end event and full CPU-reference validation are outside event timing. Each group validates its final output. Grouping therefore changes cache reuse and the spacing between launches as well as amortizing event boundaries and startup costs.

The table reports median ns per gathered KV row using elapsed event time divided by launch count and total rows per launch. Speedup is matched FP16 time divided by INT4 time. Each control uses a 256 MiB source and destination, deterministic 32-bit words and full CPU comparison after every window. COPY is CUDA device-to-device transfer with effective read-plus-write decimal GB/s, with one warm-up and four measured windows per configuration.

| Batch | Block | Layout | Single FP16 / INT4 | Grouped FP16 / INT4 | Speedup single / grouped |
|---:|---:|---|---:|---:|---:|
| 32 | 8 | contiguous | 0.898 / 0.909 | 0.620 / 0.621 | 0.988 / 0.998 |
| 32 | 8 | scattered | 0.913 / 0.875 | 0.620 / 0.621 | 1.044 / 0.998 |
| 32 | 4096 | contiguous | 0.894 / 0.922 | 0.621 / 0.621 | 0.969 / 1.000 |
| 32 | 4096 | scattered | 0.932 / 0.871 | 0.621 / 0.621 | 1.070 / 1.001 |
| 128 | 8 | contiguous | 0.611 / 0.613 | 0.543 / 0.542 | 0.997 / 1.002 |
| 128 | 8 | scattered | 0.624 / 0.617 | 0.542 / 0.542 | 1.010 / 1.000 |
| 128 | 4096 | contiguous | 0.620 / 0.614 | 0.543 / 0.542 | 1.009 / 1.003 |
| 128 | 4096 | scattered | 0.615 / 0.616 | 0.544 / 0.542 | 0.998 / 1.005 |

Grouped format ratios ranged from 0.998 to 1.005. Across the 16 format-specific conditions the median second/first position time ratio was 0.999 for singles (range 0.970-1.047) and 1.000 for groups (0.999-1.000). COPY before/after was 5,421.9/5,405.4 GB/s single and 6,435.2/6,440.8 grouped (32 transfers). NVML snapshots bracketing measured windows reported SM 2,032 MHz, memory 3,996 MHz, GPU 28-31 C, HBM 28-29 C and board power 199.459-283.821 W. Endpoint sensors have their own update cadence; the power values cannot be assigned to individual microsecond launches. This allocation supports a near-tie in sustained gather and shows that timing-window choice matters. It does not diagnose the earlier placement retrospectively.

[Raw bundle](evidence/) | [Earlier four-GPU audit](../../docs/blog/h200-kv-gather.md#four-gpu-timing-audit). Replay with python kv_gather/verify_diagnostic.py from the repository root.
