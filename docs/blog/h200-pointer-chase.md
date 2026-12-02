# Following one load across the H200's 60 MiB L2

At 56 MiB, a single H200 thread took 242.3 ns per dependent load. At 60 MiB it took 253.0 ns, and at 64 MiB it took 266.4 ns. Crossing the reported L2 capacity added to a rise already visible at 32 MiB. The first two working sets, 4 and 16 MiB, both measured 145.4 ns/load. By 192 MiB the median reached 323.7 ns/load, 2.23 times the 4 MiB value.

![Median ns/load against node-array footprint, with a dashed line at 60 MiB and a lower panel showing HBM temperature and clock readings](h200-pointer-chase.png)

Points are medians of five measured traversals per size. Error bars span their minimum and maximum and are mostly smaller than the markers. At 60 MiB, for example, the five traversals spanned 252.9–253.4 ns/load. The lower panel spans all ten bracketing temperature readings per working set. At 128 MiB they ranged from 29 to 30 °C. All measured endpoints reported 1,980 MHz SM and 3,201 MHz memory. [All eleven medians and ranges](../../results/pointer-chase/)

## Why make the next address depend on the last load?

The COPY experiments let many threads issue independent requests. Here a single CUDA thread reads a four-byte index from a 32-byte aligned node. Only after that index arrives can the thread form the address for its next load. A seeded shuffle links every node into one cycle. The kernel uses an explicit `ld.global.cg.u32` instruction to request caching at L2. A 60 MiB footprint contains 1,966,080 nodes, and each traversal follows 1,966,079 links. [Kernel and host harness](../../pointer_chase/bench.cu)

The host times each kernel with CUDA events and checks its final index against the expected position in the shuffled cycle. Every size gets one warm-up, then five timed traversals with different starting positions in the same cycle. Measured nanoseconds per load include the loop, address calculation and amortized kernel overhead. The size on the horizontal axis counts the complete node array, including each node's padding. [Raw timings, telemetry and disassembly](../../results/pointer-chase/evidence/)

## What the slope tells us

From 48 to 72 MiB the median rose from 231.6 to 284.4 ns/load while both clock readings and the 29 °C HBM reading stayed the same at the measured endpoints. The reported L2 capacity is a reference point for interpreting that slope. We have no cache-hit, address-translation or DRAM-command counters for these traversals, and endpoint snapshots cannot resolve brief clock changes. The data establish the latency curve for this access pattern on one allocation. Inferring CAS latency or a cache-miss penalty from the two ends of the curve would require additional measurements. [Replay guide](../pointer-chase.md)
