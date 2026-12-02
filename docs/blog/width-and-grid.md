# Why a wider COPY helped one H200 grid twice as much

At 32 copies per timing window, switching from scalar FP32 to `float4` gained **1,726.8 GB/s** on a 528-block grid and **743.7 GB/s** on a 262,144-block grid. The same change in access width had a different payoff depending on how the work reached the GPU.

The preceding experiment had shown that HBM Bench and BabelStream agreed within 0.2% when they timed the same compiled kernel at 32 copies. Their original kernels still differed in both access width and launch dimensions. Here we crossed those two factors on one Runpod H200 in US-NC-1, using the same templated grid-stride COPY loop and CUDA-event timer for every cell. [Previous harness experiment](one-h200-two-timers.md) · [Frozen protocol](../../copy_geometry/README.md)

## Four ways to copy one GiB

Both arrays contained 268,435,456 FP32 values. A scalar iteration copied four bytes; a `float4` iteration copied 16 bytes, reducing the number of elements presented to the loop to 67,108,864. The compact launch used four blocks per SM on the 132-SM H200, with 256 threads per block. The larger launch used 262,144 blocks of 1,024 threads. Those dimensions stayed fixed when the element width changed. The archived machine code confirms scalar and 128-bit global loads and stores. [CUDA source](../../copy_geometry/bench.cu) · [Disassembly](../../results/copy-geometry/evidence/copy.sass)

![Three panels comparing both launch grids at scalar and float4 widths for 1, 32 and 100 copies](h200-copy-grids.png)

Bars show median effective decimal GB/s for repeats 2–8. Whiskers show their full range; several are narrower than the plotted line. Each completed copy counts one GiB read and one GiB written.

| Blocks × threads | Element width | 1 copy | 32 copies | 100 copies |
|---|---|---:|---:|---:|
| 528 × 256 | Scalar FP32 | 2,136.1 | 2,144.7 | 2,145.6 |
| 528 × 256 | float4 | 3,837.2 | 3,871.5 | 3,872.0 |
| 262,144 × 1,024 | Scalar FP32 | 2,172.9 | 2,180.1 | 2,181.0 |
| 262,144 × 1,024 | float4 | 2,908.4 | 2,923.8 | 2,924.7 |

## Why grid size changes the width comparison

![Within-grid float4 gains at 1, 32 and 100 copies: approximately 80% on the compact grid and 34% on the larger grid](h200-copy-width-gain.png)

Read the 32-copy column in two directions. Holding the compact grid fixed, widening increased throughput by 80.5%; holding the larger grid fixed, it gained 34.1%. Now hold width fixed instead. Moving scalar COPY to the larger grid gained 1.7%, while moving `float4` there lost 24.5%. The direction reversed. Extending the window to 100 copies barely changed any of the four medians.

The compact grid has 135,168 threads that revisit the input in strides. The larger grid launches one thread per scalar value. With four values packed into each vector, only one quarter of its threads have a vector to copy on their first loop test. This explains what work assignment changed. The experiment does not establish how much time was spent scheduling excess blocks, or separate the effects of block count and threads per block. A separately sized vector grid would answer a different question.

## Timing, checks and limits

For each window the runner poisoned the destination, synchronized, recorded a start event, issued 1, 32 or 100 copies, then recorded and synchronized the end event. A full-array known-answer check followed outside the timed region. Cell order rotated across repeats. All 96 timed windows and 12 warm-ups passed. Repeat 1 is retained separately in the packet. Effective GB/s is computed as `2 × 2^30 × copies / (event_ms × 10^6)`. Physical HBM transactions were outside this measurement.

These data cover one device and one array size. They explain why the two original grid/width combinations can produce different payload rates; the original external-reference validation gate remains failed. [Verified raw bundle](../../results/copy-geometry/evidence/) · [Packet with repeat ranges](../../results/copy-geometry/packet.json) · [Replay and graph instructions](../copy-geometry.md)

## When increasing threads per block reverses the result

The first experiment changed both launch dimensions together. A second H200 allocation filled in the two missing geometries, crossing 528 and 262,144 blocks with 256 and 1,024 threads per block for each access width. All comparisons below use that second allocation. Each panel connects the two measured block sizes for a fixed block count.

![Scalar COPY at 1, 32 and 100 copies. Increasing threads per block improves the 528-block grid and slows the 262,144-block grid.](h200-crossed-scalar.png)

At 32 copies, scalar bandwidth rose from 2,144.5 to 3,025.1 GB/s on the compact grid (+41.1%). It fell from 3,209.1 to 2,181.3 GB/s on the large grid (-32.0%). A scalar COPY covers 268,435,456 elements. At 262,144 blocks of 256 threads each thread copies four elements in four grid-stride iterations. At 1,024 threads it copies exactly one. Even with useful work for every thread, increasing block size slowed this grid.

![Float4 COPY at 1, 32 and 100 copies. The large grid leads at 256 threads and trails at 1,024 threads in every panel.](h200-crossed-float4.png)

Vectorizing changes the mapping. The same input contains 67,108,864 float4 elements, exactly one per launched thread at 262,144 blocks of 256. That geometry led at every window length, reaching 4,276.9 GB/s at 32 copies. Raising the thread count fourfold leaves three quarters of launched threads with no vector to copy and bandwidth falls to 2,925.0 GB/s (-31.6%). On the compact grid the same change moves from 3,870.5 to 3,952.2 GB/s (+2.1%). Both compact configurations revisit the array in strides.

The crossover persists from one launch to 100. At fixed thread count, increasing blocks helps at 256 and hurts at 1,024. At fixed block count, increasing threads helps at 528 blocks and hurts at 262,144. The scalar result rules out empty vector threads as a complete explanation. Actual residency, warp stalls and physical HBM traffic were not measured in these windows, so the timings cannot assign the penalty to a hardware mechanism.

Each median uses seven repeats on one H200, with a 1 GiB source and 1 GiB destination. All 24 warm-ups and 192 measured windows passed the full-destination check. The archived CUDA events yield effective read-plus-write GB/s. Repeat 1 and the ranges of repeats 2-8 are available for each cell. [All 24 medians](../../results/copy-block-threads/) · [Verified raw bundle](../../results/copy-block-threads/evidence/) · [Replay instructions](../copy-geometry.md)
