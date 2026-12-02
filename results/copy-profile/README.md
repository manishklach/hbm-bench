# H200 COPY crossover profile

One H200 ran the eight width/grid combinations at 32 copies per CUDA-event window. Nsight Compute returned ERR_NVGPUCTRPERM on its first collection. This bundle contains no warp-stall counters or per-kernel Nsight achieved occupancy. The [diagnostic](evidence/ncu-0.csv) records the host restriction.

NVML GPM supplied device-wide observed SM occupancy and DRAM bandwidth utilization between snapshots bracketing each event window. Only 1-3 of seven steady repeats per cell returned both metrics at 32 copies. Single-window samples are sensitive to the sampling interval. We therefore repeated each cell with 512 consecutive copies, giving seven usable steady samples per cell. Effective payload GB/s at both lengths agreed within 0.1% throughout. Each process runs one geometry, checks the full destination after each window and excludes warm-up and repeat 1 from the medians. Width 4 B is scalar FP32 and 16 B is float4.

| Blocks | Threads | Width | Copies | Effective GB/s | GPM samples / 7 | Occupancy % | DRAM BW % |
|---:|---:|---|---:|---:|---:|---:|---:|
| 528 | 256 | 4 B | 32 | 2,146.1 | 3 | 48.2 | 44.2 |
| 528 | 256 | 4 B | 512 | 2,145.6 | 7 | 48.3 | 44.5 |
| 528 | 256 | 16 B | 32 | 3,871.6 | 1 | 38.1 | 62.2 |
| 528 | 256 | 16 B | 512 | 3,871.9 | 7 | 47.8 | 80.2 |
| 528 | 1,024 | 4 B | 32 | 3,026.5 | 2 | 75.9 | 50.9 |
| 528 | 1,024 | 4 B | 512 | 3,025.0 | 7 | 94.5 | 62.7 |
| 528 | 1,024 | 16 B | 32 | 3,953.8 | 1 | 46.9 | 43.7 |
| 528 | 1,024 | 16 B | 512 | 3,951.8 | 7 | 88.3 | 81.8 |
| 262,144 | 256 | 4 B | 32 | 3,210.6 | 2 | 30.0 | 24.0 |
| 262,144 | 256 | 4 B | 512 | 3,209.9 | 7 | 83.9 | 66.5 |
| 262,144 | 256 | 16 B | 32 | 4,276.9 | 1 | 57.3 | 65.7 |
| 262,144 | 256 | 16 B | 512 | 4,275.9 | 7 | 76.5 | 88.4 |
| 262,144 | 1,024 | 4 B | 32 | 2,182.7 | 2 | 56.9 | 41.8 |
| 262,144 | 1,024 | 4 B | 512 | 2,182.5 | 7 | 62.2 | 45.3 |
| 262,144 | 1,024 | 16 B | 32 | 2,924.0 | 2 | 46.7 | 52.9 |
| 262,144 | 1,024 | 16 B | 512 | 2,924.7 | 7 | 53.0 | 60.6 |

At 262,144 blocks, raising threads per block from 256 to 1,024 reduced sustained occupancy by 21.7 percentage points for scalar and 23.5 points for float4. DRAM utilization fell alongside effective bandwidth. At 528 blocks occupancy increased for both widths. These measurements support reduced active warp residency as a correlate of the large-grid loss. They cannot distinguish scheduler stalls, memory latency or block turnover. On the large grid scalar work shrinks from four values per thread to one, while the float4 launch moves from one vector per thread to useful work for one quarter of launched threads. The scalar result shows that empty threads alone cannot account for the shared crossover.

Replay the inventory, correctness, dimensions, repeat coverage and derived medians with `python copy_geometry/verify_profile.py` from the repository root. [Raw bundle](evidence/) · [Prior crossed experiment](../copy-block-threads/)
