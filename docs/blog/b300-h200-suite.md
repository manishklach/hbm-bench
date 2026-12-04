# Where the B300 pulls ahead of the H200 in the memory suite

At 64 MiB per array, the B300 SXM6 AC sustained roughly twice the H200 throughput on read, stride-32 and gather. At 256 MiB, sequential read converged to within 2%, while gather kept a 43% advantage. Which access pattern you time and how much data it touches both change the comparison.

Both allocations ran the same integer kernels from source `c5004b7`, compiled with CUDA 13.0.88 for their native architectures, under driver 595.112.07. Each point is the median of five measured repetitions after one checked warm-up. Whiskers cover the observed minimum and maximum. Each panel has its own vertical scale. The H200 ran in US-NC-1 and the B300 in US-WA-2. The ranges describe variation within one allocation per GPU. [H200 JSON](../../results/suite-h200/report.json) · [B300 SXM6 AC JSON](../../results/suite-b300/report.json)

## Streaming and indexed bandwidth

![Six panels comparing read, write, COPY, TRIAD, stride-32 and gather throughput by size](b300-h200-bandwidth.png)

At 4 MiB the H200 led on median COPY, 1,160 to 904 GB/s. At 64 and 256 MiB the ordering reversed. At 256 MiB the B300 reached 2,271 GB/s on COPY and 2,945 GB/s on TRIAD, gains of 10% and 14%. Write showed a larger gain of 38%. These rates count useful bytes specified by each kernel. Inferring physical HBM traffic would require hardware counters.

## Dependent-load latency

![Pointer chase medians and repeat ranges for both GPUs at all three sizes](b300-h200-latency.png)

At 4 MiB, the H200 completed a dependent load in 142.63 ns and the B300 in 150.10 ns. At 64 MiB the H200 rose to 250.03 ns while the B300 reached 173.63 ns. By 256 MiB the medians were 331.25 and 336.67 ns respectively. Each load supplies the address of the next, so this curve measures the wait along a serial dependency chain. The middle footprint exceeds the H200's reported 60 MiB L2 capacity. Three sizes and elapsed time alone cannot establish which cache or translation events caused the gap.

## Host and device transfers

![Pinned H2D, pinned D2H and D2D payload throughput across all three sizes](b300-h200-transfers.png)

At 256 MiB the B300 moved 3,014 GB/s from device memory to device memory, compared with 2,045 GB/s on H200. Pinned host transfers on the two machines reached 55–57 GB/s in either direction. These host rates include the path between CPU and GPU. Each transfer counts payload once, whereas kernel COPY counts each byte read and each byte written.

[Full median table](../../results/suite-b300/README.md) · [Verification and figure reproduction](../suite.md#compare-the-b300-sxm6-ac-and-h200)
