# When does packed INT4 make H200 KV gather faster?

At batch 128, packed INT4 produced the same dense FP16 keys and values faster in all four matched comparisons. The largest gain came with 8-token scattered blocks: FP16 took 0.788 ns per gathered row and INT4 took 0.707, a 1.11× speedup including dequantization. At batch 32 the same layout reversed the result: 0.934 ns for FP16 and 1.007 for INT4.

![FP16 and INT4 median ns per gathered token with eight-launch ranges for both layouts and block sizes at batches 32 and 128](h200-kv-gather.png)

Each point divides a kernel's CUDA-event duration by the number of gathered rows. A request collects 512 rows per sequence, so a launch produces 16,384 rows at batch 32 and 65,536 at batch 128. Sub-nanosecond values describe aggregate throughput across those rows. Whiskers show the fastest and slowest of eight measured launches following one warm-up. At batch 128 even the slowest INT4 repeat finished faster per row than the fastest FP16 repeat in each matched condition. At batch 32 the ranges overlapped in all four pairs. These ranges describe repeated launches on one allocation. [Medians and raw timings](../../results/kv-gather/)

## Where the fourfold reduction goes

Each row has 128 key elements and 128 value elements. Switching their storage from FP16 to packed INT4 cuts input payload from 512 to 128 bytes. The INT4 kernel also reads two FP16 scales, unpacks signed nibbles and rescales every output element. Both paths read the same request and block indices and write 512 bytes of dense FP16 output. Counting those fields once per row brings logical traffic to 1,032 bytes for FP16 and 652 for INT4, a 37% reduction. This accounting explains why fourfold input compression alone gives little basis for predicting a fourfold speedup. Physical DRAM transactions and time spent in each operation were unmeasured. [Frozen workload and byte accounting](../../kv_gather/PROTOCOL.md)

## What scattering changes

The shuffled table relocates whole blocks and preserves token order within each one. A 512-row window spans at least 64 blocks of eight tokens, but can fit inside a single 4,096-token block. At batch 128 the INT4 speedups were 1.10× contiguous and 1.11× scattered with small blocks, falling to 1.04× and 1.03× with large blocks. The batch-32 small-block INT4 median increased 8.1% when blocks were scattered; scattering changed each of the other matched format/layout medians by less than 2% in magnitude. Layout, batch and format all matter when quoting a result.

All 144 launches, including warm-ups, matched the logical CPU reference bit for bit. The generated inputs are exactly representable by both paths. Quantization error on a model, attention arithmetic and end-to-end generation were outside the experiment. The same requests were reused in a fixed cell order; a second allocation would help establish how well these timing differences reproduce. [Verified bundle](../../results/kv-gather/evidence/) · [Replay guide](../kv-gather.md)
