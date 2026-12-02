# H200 COPY bandwidth by block count and threads per block

One Runpod H200 in US-NC-1 ran all 24 conditions. Each COPY reads 1 GiB and writes 1 GiB. The table reports effective decimal GB/s from CUDA events, using the median of repeats 2 through 8. Each condition also has a warm-up and a separately recorded first repeat. Within each window length, the runner rotated configuration order between repeats and checked the entire destination after every window.

| Blocks | Threads/block | Access | 1 copy | 32 copies | 100 copies |
|---:|---:|---|---:|---:|---:|
| 528 | 256 | scalar | 2,137.3 | 2,144.5 | 2,145.8 |
| 528 | 256 | float4 | 3,839.8 | 3,870.5 | 3,871.2 |
| 528 | 1,024 | scalar | 2,999.5 | 3,025.1 | 3,026.0 |
| 528 | 1,024 | float4 | 3,984.1 | 3,952.2 | 3,951.8 |
| 262,144 | 256 | scalar | 3,192.0 | 3,209.1 | 3,209.8 |
| 262,144 | 256 | float4 | 4,249.5 | 4,276.9 | 4,276.2 |
| 262,144 | 1,024 | scalar | 2,174.6 | 2,181.3 | 2,180.9 |
| 262,144 | 1,024 | float4 | 2,907.7 | 2,925.0 | 2,924.0 |

At 32 copies, increasing threads per block from 256 to 1,024 raised scalar bandwidth by 41% and float4 bandwidth by 2% on the 528-block grid. On the 262,144-block grid the same change reduced both by about 32%. The fastest configuration at every window length was float4 with 262,144 blocks and 256 threads. At 1,024 threads the large grid launches 268,435,456 threads for just 67,108,864 float4 elements, so three quarters of threads have no element to copy. That explains a difference in work assignment. These timings alone cannot apportion the slowdown among scheduling, occupancy and memory-system effects.

The [packet](packet.json) includes repeat 1 and the steady-repeat range. The [raw evidence](evidence/) includes all 216 windows, the compiled kernel disassembly, telemetry, source and build hashes, compiler, driver and revision. Replay from the repository root with `python copy_geometry/verify.py results/copy-block-threads/evidence`. The verifier checks the SHA-256 inventory, scalar/vector load and store widths, rotated order, grid dimensions, coverage and correctness flags, and recomputes bandwidth. The result covers one allocation.
