# H200 locality region sweep

Each size uses the same single-thread CUDA kernel and 2 MiB-aligned device buffer for four access orders. The fully random cycle shuffles all 32-byte nodes. Each local cycle shuffles aligned regions and visits all nodes within a region in random order before advancing. A 4 KiB, 64 KiB or 2 MiB region contains 128, 2,048 or 65,536 nodes respectively. The verifier checks the corresponding cross-region link count over each complete cycle. The random control counts crossings at 4 KiB granularity.

Sizes run in ascending order. The four-arm order rotates between sizes. All arms have one warm-up and five measured traversals at each size, each with a CPU-checked endpoint. The table reports the median of CUDA-event ns/load across those five traversals. Gaps are the random median minus the corresponding local median in ns/load. Values use unrounded medians before display.

[Raw bundle](evidence/) includes CUDA timings, expected and observed endpoints, SM and memory clocks, HBM temperatures, compiler, revision and disassembly. Replay coverage, endpoints, sensor status, region crossings, SHA-256 inventory and per-arm ranges with `python pointer_chase/verify.py --region-sweep`. To acquire the sweep on an H200 use `bash pointer_chase/run.sh --region-sweep` in a checkout with no existing evidence directory.

| MiB | Random | 4 KiB | 64 KiB | 2 MiB | Gap, 4 KiB | Gap, 64 KiB | Gap, 2 MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 145.4 | 145.4 | 145.3 | 145.3 | 0.0 | 0.0 | 0.0 |
| 16 | 145.3 | 145.3 | 145.3 | 145.3 | 0.0 | 0.0 | 0.0 |
| 32 | 179.9 | 166.0 | 167.7 | 169.2 | 14.0 | 12.2 | 10.8 |
| 48 | 231.6 | 203.5 | 202.9 | 204.4 | 28.1 | 28.7 | 27.2 |
| 56 | 242.5 | 207.3 | 206.8 | 206.2 | 35.2 | 35.7 | 36.3 |
| 60 | 253.0 | 211.5 | 211.6 | 213.0 | 41.6 | 41.4 | 40.1 |
| 64 | 265.8 | 219.5 | 219.3 | 221.4 | 46.3 | 46.5 | 44.4 |
| 72 | 284.3 | 232.5 | 232.5 | 235.6 | 51.8 | 51.8 | 48.7 |
| 96 | 305.7 | 240.3 | 240.7 | 241.2 | 65.3 | 65.0 | 64.5 |
| 128 | 315.8 | 240.4 | 240.7 | 241.0 | 75.4 | 75.1 | 74.8 |
| 192 | 323.7 | 240.4 | 240.7 | 240.8 | 83.2 | 83.0 | 82.9 |

The first clear separation occurred at 32 MiB. By 96 MiB the local arms clustered around 240-241 ns/load and stayed there through 192 MiB while random latency continued rising. At 192 MiB the three local medians spanned just 0.4 ns/load. All measured endpoint clocks were 1,980 MHz SM and 3,201 MHz memory with 29-30 C HBM. These region sizes describe software access order. This trial did not measure GPU mapping sizes, TLB misses, cache hits or page walks; the gap cannot identify a hardware page size or isolate translation cost.
