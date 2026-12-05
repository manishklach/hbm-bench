# HBM Bench

A native memory benchmark suite for CUDA GPUs and CPUs, with reproducible HBM (High Bandwidth Memory) experiments on NVIDIA GPUs.

## Run HBM Bench

Build the native suite, then run one command to measure read, write, copy, triad, strided access, random gather and dependent-load latency across working-set sizes. Opt in to pinned host transfers and device-to-device COPY with `--tests h2d,d2h,d2d`.

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release
python hbm.py run --output baseline.json
python hbm.py verify baseline.json
~~~

Each row reports the median and observed range. Save a second run and use `python hbm.py compare baseline.json candidate.json` to see per-test speedups. A single-thread CPU build also runs on machines without CUDA. [CPU and Windows builds, test definitions and CLI guide](docs/suite.md)


## B300 SXM6 AC compared with H200

At 64 MiB the dependent chase took 173.63 ns/load on B300 and 250.03 on H200. At 256 MiB their latencies were within 2%, while B300 gather and device-to-device throughput were 43% and 47% higher. Both placements ran all ten workloads at 4, 64 and 256 MiB. [Technical blog and graphs](docs/blog/b300-h200-suite.md) · [Replay guide](docs/suite.md#compare-the-b300-sxm6-ac-and-h200) · [Verified B300 JSON](results/suite-b300/report.json) · [Verified H200 JSON](results/suite-h200/report.json)

## Full H200 suite results

All ten CUDA workloads passed at 4, 64 and 256 MiB per array. At 256 MiB, integer COPY reached 2,061 effective GB/s and stride-32 reached 450 GB/s. The dependent chase took 331.3 ns/load. Pinned host-to-device and device-to-host transfers reached 55.21 and 54.97 payload GB/s, respectively. [All workloads, graphs and medians](docs/blog/h200-suite.md) | [Replay guide](docs/suite.md#replay-the-full-h200-suite) | [Verified JSON report](results/suite-h200/report.json)

## Earlier thermal trial

On one H200 at an observed 3,201 MHz memory clock, COPY sustained 3,865.1–3,867.6 effective GB/s over 44–47 °C HBM, and TRIAD sustained 4,142.7–4,146.1 GB/s over 50–52 °C. Each range covers seven matched long-window repeats. The external-reference comparison still failed its 5% gate. [Technical blog and graphs](docs/blog/h200-at-fixed-clock.md) · [Replay guide](docs/thermal-replay.md) · [Verified bundle](results/thermal/evidence/)

## Frozen pilot protocol

- One Runpod H200 SXM. FP32 arrays, each 8, 16, 32, 64, 128, 256, 512, 1024, 2048 or 4096 MiB. COPY reads one array and writes one; TRIAD reads two and writes one. Size always means bytes **per array**. Compare the total active footprint with the measured L2 capacity.
- One 16-byte vector per element of the grid-stride loop, 256 threads per block, four blocks per SM. One untimed launch before each condition. Eight timed repeats, reporting repeat 1 separately and the median of repeats 2–8. Check every destination element after every repeat against an index-dependent expected value; poison the output before timing.
- Two full sweeps. Use 32 launches per window. At 1 GiB per array also test 256 and 2048 launches in the first sweep. Record actual CUDA-event time, wall time and iteration count. GPM intervals bracket event timing and synchronization. Headline is 1 GiB TRIAD, with COPY beside it.
- Effective decimal GB/s = algorithmic read-plus-write bytes divided by CUDA-event seconds and 1e9. It includes cache-served bytes. GPM metric 10 measures percentage of theoretical DRAM bandwidth used. Scaling by the H200 SXM nameplate (4,800 decimal GB/s) gives a combined-direction estimate. Direct hardware byte counts are a separate, optional observation.
- Repeatability criterion for this pilot: headline medians within 3% (absolute difference divided by first median) and sample coefficient of variation at most 3% in each seven-repeat set.
- External comparison: BabelStream CUDA revision e01b4a41c98c09c5dfba486efe09cf2e8cd138b8, FP32 COPY/TRIAD at 1 and 2 GiB per array, eight iterations, median of iterations 2–8, read-plus-write decimal GB/s. Retain unrounded raw durations from the reference driver. NVIDIA bandwidthTest revision 5f97d7d0dff880bc6567faa4c5e62e389a6d6999, device-to-device COPY, same byte count and read-plus-write convention; document any limitations of the reference timing or supported sizes. Agreement threshold is 5% relative to each comparable reference. Missing or incomparable conditions remain untested.
- Publish sanitized packets, exclusions and validation outcomes whether they pass or fail. Keep physical UUIDs private. The larger proposed tool includes KV gather, pointer chasing, more GPUs and throttled-device validation. This pilot does not qualify a GPU Lottery endpoint.

## H200 pilot result

**Repeatability passed; external agreement failed.** On one 132-SM H200 with 60 MiB L2, the first 1 GiB-per-array sweep measured 4,184.9 GB/s effective TRIAD throughput and 3,833.1 GB/s effective COPY throughput. The two TRIAD medians differed by 0.089%. All 352 timed repeats passed a full-array device check.

| 1 GiB per array | HBM Bench | BabelStream before / after | NVIDIA bandwidthTest |
|---|---:|---:|---:|
| COPY, decimal GB/s | 3,833.1 | 2,181.9 / 2,183.2 | 4,245.0 |
| TRIAD, decimal GB/s | 4,184.9 | 2,900.3 / 2,901.0 | — |

The pinned BabelStream CUDA backend executes its own kernels and records individual operations. HBM Bench times windows of vectorized kernel launches; bandwidthTest times device-to-device copies. These are plausible sources of disagreement. This experiment cannot assign the discrepancy to one cause. The pinned bandwidthTest accepts signed positive integer byte counts, so the 2 GiB case was unavailable. The harness records BabelStream iteration timings and adapts the legacy CUDA sample's device-selection check for CUDA 13. Neither reference's timed kernel was edited.

**Validation verdict:** the 5% agreement requirement failed, including the 1 GiB device-copy comparison (−9.70%). The tool remains an experimental prototype. Its numbers cannot serve as a validated HBM ceiling or GPU Lottery endpoint. Throttled-device discrimination was untested.

![Working-set sweep and duration dependence of H200 DRAM activity](results/h200.png)

**Window length mattered for GPM availability.** At 1 GiB, effective COPY throughput stayed between 3,831 and 3,834 GB/s across the three first-sweep medians. Only one of seven headline-set GPM reads was valid in the ~18 ms window; all seven were valid at ~143 ms and ~1,148 ms. Those longer windows returned median DRAM bandwidth utilization of 78.98% and 79.50%. A missing reading is stored as null. Small working sets can be served by cache, so effective bandwidth there can exceed the HBM nameplate.

## Reproduce or replay

From a fresh Linux checkout on a single H200 with CUDA 13, NVML, CMake, Git, curl and Python 3 available, run `bash pilot.sh evidence`. The script fetches the pinned upstream references and expects fresh build directories. For zero-spend replay, run `python verify.py results/evidence` with Python assertions enabled or disabled. The verifier checks file inventory and hashes, all repeat groups and known-answer outcomes, then re-derives medians, variation and reference comparisons. To recreate the figure, install Matplotlib and run `python plot.py results/evidence results/h200.png`. [JSON packet](results/h200.json) · [Raw bundle](results/evidence/)

The H200 allocation in US-NC-1 ran from 20:10:19 UTC until confirmed deletion by 20:14:06 UTC on 2026-12-02. Estimated compute was $0.33 at $5.29/hour. The bundle contains model, SM count, cache size, compiler/driver, binary and source digests, sampled clocks, power and temperature. This first pilot did not retain a per-device UUID alias, per-repeat ECC or throttle counters. The result describes this allocation only. The original copy-calibration context is available in [SENTINEL](https://github.com/manishklach/sentinel-telemetry/tree/v0.9.0/results/h200-decode-activity-2026-12-02).

## Memory configuration, health and thermals

The pilot harness now writes the device-visible framebuffer capacity, reserved bytes, bus width, maximum memory clock and L2 capacity to `memory-config.json`. CUDA reports the global-memory allocation ceiling separately. NVML takes four memory-health snapshots, before and after each sweep. They record current/pending ECC mode, volatile/aggregate corrected and uncorrected device-memory errors, row-remap counts and flags, and the five spare-row availability buckets. Bank-remap buckets describe repair resources. Physical stack layout and address-to-bank mapping are unknown.

Each repeat records monotonic window boundaries and bracket reads of GPU temperature, device memory temperature, SM clock and memory clock. A separate thread polls the same fields at approximately 50 ms plus read overhead. Each poll has start/end timestamps; the raw HBM field also retains its driver-reported timestamp. A successful poll can return cached data. NVML status zero indicates success; a failed field stores its numeric status and a null value.

Run `python thermal.py results/thermal/evidence` to check the raw inventory, benchmark outcomes, telemetry status and chronology. The replay joins only polls wholly inside the repeat and flags the memory clock as observationally fixed only when both brackets and every available interior clock agree. Short windows can have zero interior polls. Rebuild the long-window figure with `python plot_thermal.py results/thermal/evidence results/thermal/temperature.png`. [H200 thermal results](results/thermal/README.md)

## Matched COPY reference experiment

At 32 one-GiB copies per window, the HBM Bench and BabelStream harnesses agreed within 0.2% for each shared kernel. Switching from the scalar kernel and its launch geometry to the vector kernel and its geometry raised measured throughput from about 2,185 to 3,832 effective GB/s. The CUDA D2D path reached about 4,245 GB/s, closely reproducing NVIDIA bandwidthTest. At the sample's native 100 copies, the event-timed D2D API and bandwidthTest measured 4,244.7 and 4,244.8 GB/s respectively. [Technical blog](docs/blog/one-h200-two-timers.md) · [Graph at 1, 32 and 100 copies](results/copy-control/throughput.png) · [Replay guide](docs/matched-copy.md) · [Verified bundle](results/copy-control/evidence/)

On a fresh H200, crossing both access widths with both exact grid configurations showed that float4 increased effective COPY bandwidth by 80.5% on the compact grid and 34.1% on the larger grid at 32 copies per window. The compact float4 kernel sustained 3,871.5 effective GB/s at 32 copies per window. [Technical blog](docs/blog/width-and-grid.md) · [Both grids at 1, 32 and 100 copies](docs/blog/h200-copy-grids.png) · [Width gains](docs/blog/h200-copy-width-gain.png) · [Replay guide](docs/copy-geometry.md) · [Verified bundle](results/copy-geometry/evidence/)

## H200 block count and threads per block

The [24-condition COPY comparison](results/copy-block-threads/) isolates both launch dimensions for scalar and float4 access. At 32 copies, float4 reached 4,277 GB/s with 262,144 blocks of 256 threads. Increasing to 1,024 threads on that grid reduced throughput to 2,925 GB/s.

At 528 blocks, raising threads per block from 256 to 1,024 improved both scalar and float4 bandwidth. At 262,144 blocks it reduced both by about 32% at 32 copies. The crossover held at 1 and 100 copies on this allocation. [Technical blog and graphs](docs/blog/width-and-grid.md#when-increasing-threads-per-block-reverses-the-result) · [Verified bundle](results/copy-block-threads/evidence/) · [Replay guide](docs/copy-geometry.md#replay-the-crossed-block-count-experiment)

[H200 crossover profile](results/copy-profile/) compares measured SM occupancy, DRAM bandwidth utilization and effective GB/s across all four grids and both widths, with the Nsight counter-access diagnostic.

## H200 dependent-load latency

The [pointer-chase sweep](results/pointer-chase/) measures one dependent global load at a time across 4-192 MiB, including the 60 MiB L2 boundary. Each repeat includes SM clock, memory clock and HBM temperature snapshots. [CUDA kernel](pointer_chase/bench.cu)

Median latency rose from **145.4 ns/load at 4 and 16 MiB** to **253.0 ns/load at 60 MiB** and **323.7 ns/load at 192 MiB**. Measured endpoints reported 1,980 MHz SM, 3,201 MHz memory and 29–30 °C HBM. [Technical blog and graph](docs/blog/h200-pointer-chase.md) · [Replay guide](docs/pointer-chase.md) · [Verified bundle](results/pointer-chase/evidence/)

![H200 dependent-load latency across 4–192 MiB, with the reported 60 MiB L2 capacity marked](docs/blog/h200-pointer-chase.png)

[H200 page-local versus global random traversal](results/page-local/) reduced the 60 MiB median from 259.6 to 215.6 ns/load on the same allocation. Both curves began rising below 60 MiB.

At 192 MiB the paired curves reached 335.6 ns/load for fully random access and 246.9 ns/load for 4 KiB-local access. Grouping may improve translation reuse alongside cache and DRAM locality. This run measured the combined access-order effect. [Technical analysis](docs/blog/h200-pointer-chase.md#random-versus-page-local-traversal) · [Replay guide](docs/pointer-chase.md#paired-locality-sweep) · [Verified paired bundle](results/page-local/evidence/)

![Random and page-local H200 dependent-load latency with the 60 MiB L2 boundary marked](docs/blog/h200-page-local.png)

[H200 locality region sweep](results/region-sweep/) compares fully random access with 4 KiB, 64 KiB and 2 MiB regions across all eleven footprints. At 192 MiB the three local medians were 240.4-240.8 ns/load versus 323.7 globally random.

The first clear gap appeared at 32 MiB. At the 60 MiB L2 marker, the local orders saved 40.1–41.6 ns/load. From 96 through 192 MiB all three local curves stayed near 240–241 ns/load as fully random latency continued rising. [Technical analysis](docs/blog/h200-pointer-chase.md#how-large-does-a-locality-region-need-to-be) · [Replay guide](docs/pointer-chase.md#four-order-region-sweep) · [Verified bundle](results/region-sweep/evidence/)

![H200 random, 4 KiB, 64 KiB and 2 MiB locality latency curves and their gaps at each footprint](docs/blog/h200-locality-regions.png)

[Fixed-footprint interleaving](results/interleave/) holds 128 MiB constant. Latency rises from 240.4 ns/load with one region to 316.7 with 32,768 regions in rotation, versus 315.8 for fully random access.

The largest increase between adjacent doublings was **34.1 ns/load**, from 259.0 at 8,192 regions to 293.1 at 16,384. Both configurations cross a 4 KiB boundary on every link. Doubling the number of loads between successive visits to a region changes opportunities for translation and cache reuse. [Technical analysis](docs/blog/h200-pointer-chase.md#interleaving-regions-at-a-fixed-128-mib) · [Replay guide](docs/pointer-chase.md#fixed-footprint-interleave-sweep) · [Verified bundle](results/interleave/evidence/)

![H200 median ns/load at fixed 128 MiB versus region count, with region-local and fully random baselines](docs/blog/h200-interleave.png)


[Fine interleave sweep](results/interleave-fine/) measured 261.0 to 296.2 ns/load across nine counts from 8,192 to 16,384 on one H200, with 12 repeats and same-run local and random controls.

The fine sweep gained **35.2 ns/load** between the two widths that divide the buffer evenly. Intermediate measurements include shorter final groups. The 12,288-region configuration, for example, spends one quarter of its node visits in a group of 8,192. [Technical blog](docs/blog/h200-pointer-chase.md#fine-interleave-results) · [Replay guide](docs/pointer-chase.md#fine-interleave-sweep) · [Verified bundle](results/interleave-fine/evidence/)

![Fine H200 interleave sweep at 128 MiB with repeat ranges and local and random controls](docs/blog/h200-interleave-fine.png)

## KV gather

The [frozen KV gather protocol](kv_gather/PROTOCOL.md) compares contiguous and scattered block placement for FP16 and packed signed INT4, including scale reads, dequantization and dense FP16 output. The runner checks every output against a CPU reference and reports ns per gathered KV token plus logical byte accounting. On one H200, INT4 showed a 1.03-1.11x median gather speedup at batch 128 and mixed results at batch 32. [Verified comparison and raw timings](results/kv-gather/)

At batch 128, the 8-token block speedups were 1.10× for contiguous and 1.11× for scattered placement. At batch 32 all matched repeat ranges overlapped. Each point below counts dequantization and dense FP16 writes and reports time per gathered row across the batch. [Technical blog](docs/blog/h200-kv-gather.md) · [Replay guide](docs/kv-gather.md) · [Verified bundle](results/kv-gather/evidence/)

![H200 KV gather FP16 and INT4 medians and repeat ranges for all 16 conditions](docs/blog/h200-kv-gather.png)

[Second H200 replication](results/kv-gather-replica/) reproduced the batch-128 INT4 advantage across all four comparisons, with 1.117-1.125x speedup on 8-token blocks and 1.040-1.045x on 4,096-token blocks.

At batch 32, the first GPU's slowdown for scattered 8-token INT4 blocks became a tie on the second. The batch-128 advantage held on both devices for both layouts and block sizes. [Technical comparison](docs/blog/h200-kv-gather.md#what-replicated-on-a-second-h200) · [Replay guide](docs/kv-gather.md#two-gpu-comparison) · [First bundle](results/kv-gather/evidence/) · [Second bundle](results/kv-gather-replica/evidence/)

![FP16 versus INT4 ns per gathered row on both H200s across both batches, layouts and block sizes](docs/blog/h200-kv-gather-replication.png)

[Three-GPU KV gather comparison](results/kv-gather-b300/) adds B300 SXM6 AC. At batch 128, both formats measured about 0.609 ns/token on B300; the INT4 speedup seen on the two H200s did not replicate on this allocation.

At batch 128 with scattered 8-token blocks, B300 took 0.609 ns per gathered KV row for both FP16 and INT4. The corresponding H200 pairs were 0.788/0.707 and 0.811/0.720. Each kernel writes the same dense FP16 output, and the INT4 timing includes dequantization. [Technical analysis](docs/blog/h200-kv-gather.md#does-the-batch-128-advantage-carry-over-to-b300) · [Replay guide](docs/kv-gather.md#three-gpu-comparison) · [H200 #1 bundle](results/kv-gather/evidence/) · [H200 #2 bundle](results/kv-gather-replica/evidence/) · [B300 bundle](results/kv-gather-b300/evidence/)

![FP16 and INT4 latency per gathered KV row on B300 and both H200s, across both batches, layouts and block sizes](docs/blog/b300-h200-kv-gather.png)

[Second B300 and four-GPU comparison](results/kv-gather-b300-replica/) shows batch-128 FP16/INT4 median time ratios of 0.961-1.017 on the second B300. The first B300's near-identical medians did not fully reproduce; neither showed the consistent batch-128 INT4 gain seen on both H200s.

**Four-GPU timing audit.** B300 #2 was slower than B300 #1 at 127 of 128 matched repeat positions. At batch 128, its last four launches were faster in median than its first four in all eight conditions. Keeping only those last four still left 1.26–4.14 µs extra per launch versus B300 #1. The archive establishes the timing pattern; identifying the hardware cause requires telemetry collected during the launches. [All eight repeats on four GPUs](docs/blog/h200-kv-gather.md#four-gpu-timing-audit) · [Replay guide](docs/kv-gather.md#four-gpu-repeat-audit) · [H200 #1](results/kv-gather/evidence/) · [H200 #2](results/kv-gather-replica/evidence/) · [B300 #1](results/kv-gather-b300/evidence/) · [B300 #2](results/kv-gather-b300-replica/evidence/)

[Balanced B300 diagnostic](results/kv-diagnostic/) alternates format order, compares single launches with 256-launch windows, and brackets the run with COPY controls. Grouped batch-128 FP16/INT4 ratios were 1.000-1.005.

The median second/first format-position ratio was 0.999 for single launches and 1.000 for grouped windows. Grouped COPY measured 6,435 GB/s before gather and 6,441 GB/s afterward. Bracketing readings showed 2,032 MHz SM and 3,996 MHz memory throughout the measured windows' endpoints. [Technical analysis and figure](docs/blog/h200-kv-gather.md#balanced-b300-diagnostic) · [Replay guide](docs/kv-gather.md#balanced-b300-diagnostic) · [Verified diagnostic bundle](results/kv-diagnostic/evidence/)

![Single versus grouped B300 FP16 and INT4 gather times at both batches, layouts and block sizes](docs/blog/b300-kv-diagnostic.png)

[B300 SXM6 AC and H200 comparison](results/suite-b300/) pairs all ten workloads at each size and links both verified reports.

[Verified H200 suite run](results/suite-h200/) covers every CUDA workload and all three transfer directions at 4, 64 and 256 MiB per array.

## H200 KV swap during a tool wait

For a 32,768-token FP16 prefix (4 GiB), median resumed TTFT was 8.636 ms resident, 87.398 ms with on-demand restoration and 8.633 ms with prefetch during a 250 ms tool wait. The two restore modes moved 54.447 and 54.530 GB/s, respectively. Six repetitions per mode on one H200 used a seeded decoder and a contiguous pinned snapshot. [Benchmark protocol](kv_swap/README.md) · [Verified timings](results/kv-swap-h200/report.json) · [Acquisition hashes](results/kv-swap-h200/swap.sha256)

[Technical blog and both graphs](docs/blog/h200-kv-swap.md) · [Reproduce the figure](docs/suite.md#replay-the-h200-kv-swap)

### Shorter tool waits on H200

At 75 ms, prefetch still added 2.818 ms over resident TTFT. At 79 ms, both medians rounded to 8.510 ms. A 4 GiB restore at the measured 55.1 GB/s takes about 78 ms. [TTFT and bandwidth graphs](docs/blog/h200-kv-swap.md#how-much-tool-wait-hides-the-copy) · [Eight verified JSON reports and full median table](results/kv-wait-h200/)

## Agentic prefix-cache hit rate

On a twelve-session synthetic H200 replay, a 2 MiB GPU cache served 4/48 returning prefixes in full. Adding 16 MiB of pinned host capacity raised full reuse to 36/48, including the same four fully GPU-resident hits. The benchmark reports full-prefix hits, token reuse, recomputation and resumed TTFT for six cache budgets. [Capacity graphs, protocol and verified per-turn measurements](results/agent-cache-h200/)

The four-session trace reached 13/16 full hits at 2/4 MiB GPU/host, compared with 14/48 for twelve sessions. [Full-prefix and GPU-ready rates, recomputation and TTFT graphs](docs/blog/h200-agent-cache.md) · [Verified per-turn JSON](results/agent-cache-h200/report.json)

[Partial-prefix reuse graphs and tables](results/agent-cache-partial/) cover exact prefix lengths, saved tokens per returning turn and latency by hit class on both GPUs.

### Partial-prefix results on H200 and B300 SXM6 AC

The twelve-session trace recorded 16 partial hits in 288 turn/budget observations. Median resumed TTFT for partial hits was 2.593 ms on H200 and 1.849 ms on B300. On both devices, increasing pinned host cache from 0 to 16 MiB at a fixed 2 MiB GPU budget raised mean prior tokens saved per return from 240 to 1,264. [Technical blog and graphs](docs/blog/h200-agent-cache.md#partial-prefix-reuse-on-h200-and-b300-sxm6-ac) · [H200 JSON](results/agent-cache-h200/report.json) · [B300 JSON](results/agent-cache-b300/report.json)

### Shared versus private prefixes on H200

At 4,096 initial tokens, sharing raised full-prefix hits from 11/48 to 19/48 and mean prior tokens saved per return from 1,312 to 4,379. Median resumed TTFT fell from 9.533 to 1.442 ms. [Graphs for all four lengths](docs/blog/h200-agent-cache.md#when-twelve-agents-share-the-same-starting-prefix) · [Verified per-request JSON](results/shared-prefix-h200/report.json) · [Replay guide](docs/suite.md#replay-shared-and-private-prefixes-on-h200)

### B300 SXM6 AC replication

Both GPUs matched on all 480 cache outcomes. At 4K, sharing lowered median resumed TTFT from 9.406 to 1.495 ms on B300 and from 9.533 to 1.442 ms on H200. [Paired hit-rate, token-savings and latency graphs](docs/blog/h200-agent-cache.md#shared-prefixes-on-b300-sxm6-ac-and-h200) · [Verified B300 JSON](results/shared-prefix-b300/report.json) · [Verified H200 JSON](results/shared-prefix-h200/report.json)

### Six cache budgets on H200

With 2 MiB of GPU KV and 16 MiB of pinned host KV, shared prefixes achieved 48/48 full hits at 512, 1,024, 2,048 and 4,096 tokens. Private full hits fell from 48/48 to 22/48 across those lengths. [Shared and private hit rates, token savings and resumed TTFT](docs/blog/h200-agent-cache.md#how-the-kv-budget-changes-the-benefit-of-sharing-on-h200) · [All six verified JSON reports and replay](docs/suite.md#replay-the-six-budget-h200-prefix-sweep)

### Six-budget replication on B300 SXM6 AC

H200 and B300 agreed on all 2,880 paired cache outcomes. At 4K with 2 MiB GPU and 4 MiB host KV, sharing raised mean tokens saved per return from 1,312 to 4,379. Median resumed TTFT fell from 9.475 to 1.496 ms on B300 and from 9.289 to 1.436 ms on H200. [Hit-rate, savings and latency graphs](docs/blog/h200-agent-cache.md#six-cache-budgets-on-b300-sxm6-ac-and-h200) · [All twelve verified JSON reports](docs/suite.md#compare-the-six-budget-sweeps)

[Resumed TTFT tails by prefix length and hit class](results/shared-budget-tails/) compares empirical p50, p95 and p99 for shared and private prefixes across all six H200 and B300 budgets, with counts per arm.

### Resumed TTFT tails on H200 and B300

At 4K with 2 MiB GPU and 4 MiB host KV, private-to-shared p95 fell from 11.339 to 3.564 ms on H200 and from 11.553 to 3.699 ms on B300. Each arm had 48 returning turns per GPU. Empirical p99 is the observed maximum in every nonempty group. [Percentile graphs and hit-class counts](docs/blog/h200-agent-cache.md#which-returns-set-the-latency-tail-on-h200-and-b300) · [Verified CSV](results/shared-budget-tails/resumed-ttft.csv)

### Long H200 4K tail trial

Across 1,024 returns per arm, sharing reduced p99 resumed TTFT from 10.227 to 3.354 ms. Of 993 shared partial hits, 981 recovered the entire 4K starting prefix and still needed to recompute later session history. [Hit-class graph and counts](docs/blog/h200-agent-cache.md#a-longer-h200-trial-at-4k) · [Verified JSON](results/long-tail-h200/report.json) · [Replay guide](docs/suite.md#replay-the-long-h200-tail-trial)

### Long 4K tail replication on B300 SXM6 AC

Sharing reduced overall p99 resumed TTFT from 11.939 to 3.849 ms on B300 and from 10.227 to 3.354 ms on H200. On each GPU, 993 of 1,024 shared returns were partial hits and none missed completely. [Hit-class graphs and sample counts](docs/blog/h200-agent-cache.md#long-4k-tail-replication-on-b300-sxm6-ac-and-h200) · [Verified B300 JSON](results/long-tail-b300/report.json) · [Verified H200 JSON](results/long-tail-h200/report.json) · [Replay guide](docs/suite.md#compare-long-4k-tails-on-b300-and-h200)
