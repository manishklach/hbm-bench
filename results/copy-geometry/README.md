# Access width and launch geometry on H200

At 32 copies per window on a single Runpod H200, widening the global load and store from scalar FP32 to float4 increased effective bandwidth by **80.5%** on the 528-block grid and **34.1%** on the 262,144-block grid. The compact grid with float4 gave the highest median in every window length.

| Launch geometry (blocks × threads) | Access width | 1 copy | 32 copies | 100 copies |
|---|---|---:|---:|---:|
| 528 × 256 | Scalar FP32 | 2,136.1 | 2,144.7 | 2,145.6 |
| 528 × 256 | float4 | 3,837.2 | 3,871.5 | 3,872.0 |
| 262,144 × 1,024 | Scalar FP32 | 2,172.9 | 2,180.1 | 2,181.0 |
| 262,144 × 1,024 | float4 | 2,908.4 | 2,923.8 | 2,924.7 |

All rates are median effective read-plus-write GB/s (decimal) for repeats 2–8. At 32 copies the two scalar cells differed by only 1.7%, with the larger grid faster. For float4, the larger grid was 24.5% slower than the compact grid. The two factors interact, so assigning independent additive shares of the prior discrepancy would be misleading.

The larger geometry covers one thread per FP32 element. Holding it fixed when switching to float4 deliberately leaves three quarters of launched threads without a vector to copy. The compact grid reuses threads in a grid-stride loop. This design isolates access width from the two exact prior geometries. It does not isolate block size from block count or quantify the cost of idle threads on its own.

Both kernels use the same templated source, seed, 1 GiB buffers and CUDA-event boundaries. Disassembly confirms global scalar versus 128-bit load/store instructions. Each window poisons the destination, synchronizes, times the copy loop, then validates every output element. Cell order rotates across repeats. All 96 timed windows and 12 warm-ups passed. One placement and one array size limit generalization. These are effective payload rates; the original reference gate remains failed.

## Replay

From the repository root run `python copy_geometry/verify.py results/copy-geometry/evidence`. The verifier checks the inventory, compiler-emitted widths, observed grid dimensions, cell order, repeat counts and known-answer flags, then recomputes the medians and ranges. To acquire on a fresh H200 checkout run `bash copy_geometry/run.sh evidence`. [Frozen protocol](../../copy_geometry/README.md) · [Raw bundle](evidence/) · [Disassembly](evidence/copy.sass) · [Packet with ranges](packet.json) · [Earlier timing-harness comparison](../copy-control/README.md)

The H200 allocation in US-NC-1 was created at 20:33:13 UTC on 2026-12-02. Off-pod replay passed before termination. Deletion returned 204 and read-back returned 404 by 20:34:17 UTC. Estimated compute at $5.29/hour was $0.09.
