# Following one load across the H200's 60 MiB L2

At 56 MiB, a single H200 thread took 242.3 ns per dependent load. At 60 MiB it took 253.0 ns, and at 64 MiB it took 266.4 ns. Crossing the reported L2 capacity added to a rise already visible at 32 MiB. The first two working sets, 4 and 16 MiB, both measured 145.4 ns/load. By 192 MiB the median reached 323.7 ns/load, 2.23 times the 4 MiB value.

![Median ns/load against node-array footprint, with a dashed line at 60 MiB and a lower panel showing HBM temperature and clock readings](h200-pointer-chase.png)

Points are medians of five measured traversals per size. Error bars span their minimum and maximum and are mostly smaller than the markers. At 60 MiB, for example, the five traversals spanned 252.9–253.4 ns/load. The lower panel spans all ten bracketing temperature readings per working set. At 128 MiB they ranged from 29 to 30 °C. All measured endpoints reported 1,980 MHz SM and 3,201 MHz memory. [All eleven medians and ranges](../../results/pointer-chase/)

## Why make the next address depend on the last load?

The COPY experiments let many threads issue independent requests. Here a single CUDA thread reads a four-byte index from a 32-byte aligned node. Only after that index arrives can the thread form the address for its next load. A seeded shuffle links every node into one cycle. The kernel uses an explicit `ld.global.cg.u32` instruction to request caching at L2. A 60 MiB footprint contains 1,966,080 nodes, and each traversal follows 1,966,079 links. [Kernel and host harness](../../pointer_chase/bench.cu)

The host times each kernel with CUDA events and checks its final index against the expected position in the shuffled cycle. Every size gets one warm-up, then five timed traversals with different starting positions in the same cycle. Measured nanoseconds per load include the loop, address calculation and amortized kernel overhead. The size on the horizontal axis counts the complete node array, including each node's padding. [Raw timings, telemetry and disassembly](../../results/pointer-chase/evidence/)

## What the slope tells us

From 48 to 72 MiB the median rose from 231.6 to 284.4 ns/load while both clock readings and the 29 °C HBM reading stayed the same at the measured endpoints. The reported L2 capacity is a reference point for interpreting that slope. We have no cache-hit, address-translation or DRAM-command counters for these traversals, and endpoint snapshots cannot resolve brief clock changes. The data establish the latency curve for this access pattern on one allocation. Inferring CAS latency or a cache-miss penalty from the two ends of the curve would require additional measurements. [Replay guide](../pointer-chase.md)

## Random versus page-local traversal

On a second allocation, both orders measured 145.2 ns/load at 16 MiB. At 48 MiB the global shuffle took 236.5 ns/load and the page-local shuffle took 206.7. The gap therefore opened well below the reported L2 capacity. At 60 MiB the gap reached 44.0 ns/load. From 96 to 192 MiB the local curve stayed between 246.8 and 246.9 ns/load while the global curve climbed from 316.3 to 335.6.

![Two same-allocation latency curves from 4 to 192 MiB with the reported 60 MiB L2 capacity marked](h200-page-local.png)

Each point is the median of five measured traversals after one warm-up. Error bars span the measured range and are mostly smaller than the markers. Both curves come from the paired run. At each size both orders reused the same aligned device buffer, node size and kernel. The runner alternated which order went first across sizes. All measured endpoint readings were 1,980 MHz SM, 3,201 MHz memory and 33 °C HBM. [All 22 medians and repeat ranges](../../results/page-local/)

### What changed for address translation?

The fully shuffled cycle crossed a 4 KiB region boundary on more than 99% of links. The local cycle shuffled the regions and visited their 128 nodes in random order before moving on, crossing a boundary once per 128 links. Both cycles covered the same footprint. Keeping successive requests close gives the translation lookaside buffer (TLB) an opportunity to reuse a cached address translation.

That mechanism is consistent with the widening gap, but 4 KiB is our grouping choice. The GPU mapping page size, TLB misses and page walks were unobserved. Grouping also changes how soon nearby cache sectors and DRAM addresses are revisited. The 44.0 ns/load difference at 60 MiB measures the combined effect of reordering. Even with local ordering, latency had already risen from 145.2 to 206.7 ns/load between 16 and 48 MiB. Neither the nominal L2 capacity nor the region crossing count alone explains the curve. [Verified paired bundle](../../results/page-local/evidence/) · [Replay guide](../pointer-chase.md#paired-locality-sweep)

## How large does a locality region need to be?

The earlier two-order trial left open whether the 4 KiB choice was special. A separate H200 run compared three region sizes with a fresh fully random control at each footprint. Every curve below comes from that four-order run. Each point is the median of five traversals following a warm-up.

![Four H200 latency curves and three random-minus-local gaps across 4 to 192 MiB, with the reported 60 MiB L2 capacity marked](h200-locality-regions.png)

At 4 and 16 MiB all four orders measured about 145 ns/load. **32 MiB was the first measured size with a clear gap.** Relative to the fully random traversal, the 4 KiB, 64 KiB and 2 MiB orders saved 14.0, 12.2 and 10.8 ns/load respectively. At 48 MiB the three savings had grown to 27.2–28.7 ns/load. At the reported 60 MiB L2 capacity they reached 40.1–41.6 ns/load. The separation grew on both sides of the marker.

Beyond 96 MiB the widening has a different shape. The three local curves stayed between 240.3 and 241.2 ns/load across 96, 128 and 192 MiB. Over those same footprints random access rose from 305.7 to 315.8 to 323.7 ns/load. At 192 MiB just 0.4 ns/load separated the three local medians, while each saved roughly 83 ns/load against random. Gaps use the unrounded medians. [All 11 footprints and gaps](../../results/region-sweep/)

### What the region sweep isolates

Each order used the same kernel and 2 MiB-aligned buffer at a given footprint. Each local cycle exhausted one shuffled region before advancing to the next. With 32-byte nodes, that gives 128, 2,048 or 65,536 dependent loads per region. The order of the four configurations rotated across footprints. Bracketing readings reported 1,980 MHz SM, 3,201 MHz memory and 29–30 °C HBM.

On this allocation, region-local traversal produced similar latencies across a 512-fold range of region sizes. That limits how much we can infer about translation from the curve: the three software groupings also change cache and DRAM locality. Identifying a GPU mapping size or estimating a TLB miss penalty would require independent translation evidence. The five repeats share one permutation per condition and describe within-run variability. [Verified region-sweep bundle](../../results/region-sweep/evidence/) · [Replay instructions](../pointer-chase.md#four-order-region-sweep)

## Interleaving regions at a fixed 128 MiB

How long can the chain leave a region before returning to it without losing the locality benefit? On one H200, the region-local control took 240.4 ns/load and the fully random control took 315.8 ns/load. Rotating between two regions crossed a 4 KiB boundary on every link and still measured 240.4 ns/load. The medians stayed within 240.3–240.7 ns/load through 256 regions.

![H200 latency versus the number of 4 KiB regions in rotation. The steepest doubling is from 8,192 to 16,384 regions, between the local and random control lines.](h200-interleave.png)

The horizontal axis counts distinct regions visited in a round of one serial pointer chain. Every configuration traversed the same 128 MiB buffer of 32-byte nodes. For the structured orders the host kept the shuffled region order and the shuffle inside each region fixed. The chain visited one node per region per round, taking 128 rounds to exhaust a group. K=1 supplied the local control. A separate shuffle of all nodes supplied the random control. Each point is a median of five measured traversals after warm-up. Bars show their minimum and maximum. [Method and complete repeat ranges](../../results/interleave/)

### Where the curve steepens

At 4,096 regions the median reached 245.4 ns/load. At 8,192 it reached 259.0 (range 256.0–262.3), then rose to 293.1 (290.2–295.3) at 16,384. That **34.1 ns/load increase** was the largest between adjacent measured doublings. With all 32,768 regions in rotation the median was 316.7, within 0.9 ns/load of fully random access.

Doubling from 8,192 to 16,384 spreads each round across 32 to 64 MiB of logical regions within the fixed 128 MiB array. The chain touches only one node per region in each round. It now issues twice as many dependent loads before returning to a given region, even though the fraction of region-crossing links was already 100%. This makes revisit distance a better description of the observed change than crossing frequency. Longer spacing could reduce translation reuse, cache reuse, or both. The 4 KiB grouping is software-defined, and the experiment recorded no TLB misses, mapping sizes or page walks. The rise cannot establish a hardware TLB capacity.

All measured endpoint readings showed 1,980 MHz SM and 3,201 MHz memory, with HBM at 29–30 °C. The repeat ranges cover one permutation per condition on one allocation. [Verified raw bundle](../../results/interleave/evidence/) · [Replay guide](../pointer-chase.md#fixed-footprint-interleave-sweep)

## Fine interleave results

In a separate H200 allocation, the fine sweep kept the footprint at 128 MiB and tested nine region counts in steps of 1,024. Median latency rose from **261.0 to 296.2 ns/load**. The 35.2 ns/load endpoint difference closely follows the 34.1 ns/load rise in the coarse sweep. The controls in this figure come from the fine run itself.

![Nine median latencies with twelve-repeat minimum-to-maximum bars, between region-local and fully random control lines](h200-interleave-fine.png)

Each condition had one warm-up and twelve measured traversals of the same cycle from different starting offsets. The region-local control measured 242.6 ns/load and fully random access measured 323.0. Every successive median increased, but several neighboring ranges overlapped. At 11,264 and 12,288 regions the medians differed by only 0.4 ns/load, with respective ranges of 273.2–278.8 and 273.3–279.3. The nine points resolve a broad rise. They offer little basis for assigning a precise threshold to an individual step. [All repeat ranges and differences from both controls](../../results/interleave-fine/)

### Why the last group matters

The array contains exactly 32,768 logical regions of 4 KiB each. At the two endpoints the division is exact: four groups of 8,192 or two groups of 16,384. Inside each full group the chain visits one node in every region before circling back to the first region. All 128 nodes per region are eventually visited.

At a nominal width of 12,288, the partition is **12,288 + 12,288 + 8,192**. One quarter of the nodes belong to that shorter last group. During its rounds a region is revisited after 8,192 loads, compared with 12,288 in the full groups. The timing includes both spacings. The graph therefore uses nominal width on the horizontal axis, and the companion table gives each tail size. The endpoint comparison is particularly informative because neither endpoint includes a short group.

Measured endpoints reported 1,980 MHz SM, 3,201 MHz memory and 27–29 °C HBM. The ranges describe repeat variability on one allocation. Separating translation reuse from cache reuse, or identifying a hardware TLB capacity, would require additional evidence. [Verified fine-sweep bundle](../../results/interleave-fine/evidence/) · [Replay guide](../pointer-chase.md#fine-interleave-sweep)
