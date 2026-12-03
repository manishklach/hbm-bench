# H200 KV gather v1 validation

One H200 ran all 16 cells of the frozen protocol. All 16 warm-ups and 128 timed launches produced dense FP16 keys and values that matched the logical CPU reference bit for bit. The figures below use medians of eight separately timed launches per cell. Ns/token is elapsed kernel time divided by all gathered KV rows. It measures throughput per row across the batch, not a single-load or generation latency.

[Raw timings for every repeat](evidence/windows.ndjson) and [replayed medians, ranges and logical bandwidth](summary.json) accompany the [protocol](../../kv_gather/PROTOCOL.md). Reproduce the summary with `python kv_gather/verify.py results/kv-gather/evidence`.

| Batch | Block tokens | Layout | FP16 ns/token | INT4 ns/token | FP16 time / INT4 time |
|---:|---:|---|---:|---:|---:|
| 32 | 8 | contiguous | 0.936 | 0.932 | 1.00x |
| 32 | 8 | scattered | 0.934 | 1.007 | 0.93x |
| 32 | 4096 | contiguous | 0.945 | 0.952 | 0.99x |
| 32 | 4096 | scattered | 0.932 | 0.936 | 1.00x |
| 128 | 8 | contiguous | 0.779 | 0.708 | 1.10x |
| 128 | 8 | scattered | 0.788 | 0.707 | 1.11x |
| 128 | 4096 | contiguous | 0.713 | 0.689 | 1.04x |
| 128 | 4096 | scattered | 0.712 | 0.691 | 1.03x |

| Batch | Block tokens | FP16 scattered vs contiguous time | INT4 scattered vs contiguous time |
|---:|---:|---:|---:|
| 32 | 8 | -0.2% | +8.1% |
| 32 | 4096 | -1.4% | -1.7% |
| 128 | 8 | +1.2% | -0.2% |
| 128 | 4096 | -0.2% | +0.3% |

At batch 128 INT4 had lower median time in all four comparisons, with the largest advantage on 8-token blocks. Batch 32 showed no consistent advantage. Both kernels materialize the same 512-byte output per row; INT4 adds unpacking and scale reads. Repetitions reuse the same requests. A 512-token window can remain inside a single 4,096-token block, so shuffling whole blocks need not scatter consecutive row reads. These measurements cover one allocation in fixed cell order; physical DRAM traffic and end-to-end attention were not measured.
