# What explains the H200 COPY reference gap?

With the same compiled kernel and the same 32-copy window, the two timing harnesses agreed within 0.2% on both kernel implementations. The roughly 75% difference between the vectorized HBM Bench path and the scalar BabelStream path persisted in either harness. The kernel implementation together with its launch geometry accounts for the large discrepancy on this allocation. This experiment did not vary access width and grid geometry independently.

| One GiB per array, 32 copies per window | HBM Bench CUDA events | BabelStream host timer | NVIDIA bandwidthTest |
|---|---:|---:|---:|
| BabelStream scalar kernel | 2,184.3 | 2,185.1 | — |
| HBM Bench vector kernel | 3,828.2 | 3,835.5 | — |
| CUDA device-to-device copy | 4,245.4 | 4,227.7 | 4,242.1 |

Rates are effective decimal GB/s, counting a read and a write. At bandwidthTest's native 100 copies, CUDA events around the same D2D API gave 4,244.7 GB/s versus the sample's 4,244.8. The vector kernel measured 3,830.2 GB/s under those events, about 9.8% below the sample. Changing the timer or extending the window therefore cannot reconcile the different copy implementations. Effective payload does not count physical HBM transactions.

![Median effective COPY throughput for matched launch windows with repeat ranges](throughput.png)

## Controls and limits

The event driver uses the HBM Bench event-record, launch-loop, record-end and event-synchronize sequence. The pinned BabelStream executable uses its actual run_all/time host-clock driver, its CUDAStream COPY dispatch, and a device synchronization per window. Both load one shared object containing the original kernel definitions. HBM Bench uses 16-byte vectors, 256 threads per block and four blocks per SM. BabelStream uses scalar FP32, 1,024 threads per block and a grid covering the whole array. Both experimental drivers use the same indexed input generator, untimed warm-up, destination poisoning and full-array check outside timing. Each path/window ran eight repeats. The summary uses medians of repeats 2–8.

NVIDIA's sample uses its original byte-pattern initializer and allocations, eight independent program invocations per window length, a configurable iteration count, full read-back after timing and the CUDA 13 device preflight adaptation. Its one-copy results were noisier than its 32- and 100-copy results. The comparison covers one H200 and one array size. The original frozen external-agreement gate still records a failure.

## Reproduce

From a fresh Linux checkout on an H200, run `bash copy_control/run.sh evidence`. For zero-spend replay run `python copy_control/verify.py results/copy-control/evidence`. To regenerate the graph run `python copy_control/plot.py results/copy-control/evidence results/copy-control/throughput.png`. The bundle includes full-precision raw timings, reference output, library linkage, build digests, BabelStream source changes, device metadata and telemetry. [Frozen protocol](../../copy_control/README.md) · [Verified raw bundle](evidence/) · [Derived packet](packet.json)

The single Runpod H200 in US-GA-2 was created at 20:26:51 UTC on 2026-12-02. All 168 timed windows passed verification off-pod before termination. Runpod returned 204 on deletion and 404 on read-back by 20:29:30 UTC. Estimated compute at $5.29/hour was $0.23.
