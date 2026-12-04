# Ten memory workloads on one H200

At 256 MiB per array, sequential COPY reached 2,061 effective GB/s. Reading every 32nd word and writing the result sequentially delivered 450 GB/s under the same read-plus-write convention. A randomized dependent load took 331 ns. These three measurements answer different questions about the same GPU: how fast it moves a stream of useful bytes, how that rate changes with access order, and how long a thread waits before it can form its next address.

The run used one H200 SXM in US-NC-1 and a native sm_90 Release build. Each of the 30 cells ran in its own process with one checked warm-up and five measured repetitions. Every marker below is the median; whiskers span the observed minimum and maximum. Footprints are per array. The bandwidth panels use their own vertical scales so the irregular and host-transfer curves remain legible. [Verified JSON report](../../results/suite-h200/report.json)

## Streaming and scattered access

![Six bandwidth kernels at 4, 64 and 256 MiB, with sequential operations in the left panel and strided and random access in the right](h200-suite-bandwidth.png)

From 4 to 256 MiB, integer TRIAD rose from 1,592 to 2,585 GB/s while random gather fell from 954 to 504 GB/s. A gather counts an index read, an indexed data read and an output write. Short windows, cache behavior and access order can all affect effective throughput. The suite measures elapsed time and known logical work; it did not record physical DRAM transactions. The scalar integer kernels also differ from the vectorized FP32 kernels in the frozen H200 pilot.

## Dependent-load latency

![Median dependent-load latency rising from 142.6 to 250.0 to 331.3 ns/load](h200-suite-latency.png)

One CUDA thread follows a seeded cycle of four-byte indices. A load must complete before the next address is known. The 64 MiB array exceeds this H200's reported 60 MiB L2 capacity, and the median rises from 142.6 ns/load at 4 MiB to 250.0 at 64 MiB and 331.3 at 256 MiB. Each repeat advances its starting position and times up to 262,143 links. Three footprint measurements cannot locate a precise cache threshold or isolate HBM chip latency.

## Transfers across the host boundary and within the GPU

![Pinned H2D and D2H payload rates on the left and device-to-device payload rate on the right](h200-suite-transfers.png)

At 4 MiB, pinned host-to-device transfer reached 50.78 GB/s and the reverse direction reached 39.11 GB/s. At 256 MiB they converged to 55.21 and 54.97 GB/s. Device-to-device transfer reached 2,044.51 GB/s of payload at that size. It counts each copied byte once. Under a read-plus-write convention the same timing would yield 4,089.01 GB/s; the suite's COPY kernel already counts both directions. The similar-looking raw values for these two operations conceal that difference.

## All measured medians

| Workload | Unit | 4 MiB | 64 MiB | 256 MiB |
|---|---|---:|---:|---:|
| Read | GB/s | 645.67 | 1,211.53 | 1,347.57 |
| Write | GB/s | 572.37 | 3,426.72 | 4,072.14 |
| COPY | GB/s | 1,159.93 | 1,885.08 | 2,060.83 |
| TRIAD | GB/s | 1,591.97 | 2,382.22 | 2,585.09 |
| Stride-32 | GB/s | 647.27 | 577.81 | 450.04 |
| Random gather | GB/s | 954.41 | 713.48 | 503.95 |
| Pointer chase | ns/load | 142.63 | 250.03 | 331.25 |
| Host to device | GB/s | 50.78 | 54.86 | 55.21 |
| Device to host | GB/s | 39.11 | 53.97 | 54.97 |
| Device to device | GB/s | 582.54 | 1,837.99 | 2,044.51 |

All 180 samples passed their acquisition-time correctness checks. Replay validates the recorded checks, sample counts, durations and byte or load accounting. This run covers one allocation. [Full repeat ranges](../../results/suite-h200/) · [Report and figure replay](../suite.md#replay-the-full-h200-suite)

The same suite was subsequently run on a B300 SXM6 AC. [Paired bandwidth, latency and transfer figures](b300-h200-suite.md)
