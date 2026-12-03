# KV gather v1 protocol

Frozen before any GPU acquisition. Run all 16 cells: batches 32 and 128, logical blocks of 8 and 4,096 tokens, identity and shuffled physical block placement, FP16 and signed packed INT4. Each sequence has 8,192 logical tokens. Gather a contiguous window of 512 requested tokens per sequence from a deterministic sequence-specific offset. All cells for a batch use identical logical requests. One token holds one key head and one value head of 128 elements each. The two block sizes occupy 4 KiB and 2 MiB of FP16 payload respectively; INT4 uses the same token boundaries and smaller physical blocks. These are software blocks.

The shuffled layout uses a deterministic Fisher-Yates permutation of all physical blocks, preserving order within each block. Both formats use the same table even for identity placement. Store K then V per token. INT4 packs the even element in the low nibble and the odd in the high nibble, signed two's complement, with one binary16 scale for K and one for V per token. The generator uses exactly representable quantized values and power-of-two scales; FP16 stores the expanded values. This isolates runtime cost and does not evaluate model quantization error.

One CUDA thread block handles one output token. Its 128 threads each gather two elements. The INT4 path reads packed codes and scales and dequantizes in the timed kernel. Both write the same dense FP16 output. Allocate, generate and upload outside timing. One warm-up and eight timed launches per cell, each separately bracketed by CUDA events in the default stream. Before each launch poison the destination. After every launch compare every output bit with the CPU oracle indexed by the original logical request. Fail immediately on an API error or mismatch. No cold-cache claim. Report the median over all eight measured launches and the min/max, retaining the individual times. Units are decimal GB/s and ns per gathered KV token. A token here means a cache row, not a generated token.

Logical accounting per output token: FP16 payload 512 B or packed INT4 payload 128 B, request index 4 B, block-table entry 4 B, scales 0 or 4 B, dense output 512 B. Payload GB/s uses stored payload only. Logical total GB/s includes the other fields once per token. Repeated warp reads, caches, transaction granularity and physical DRAM traffic are outside these estimates. Compare latency ratios only for matching batch and block size. A complete packet has 128 timed samples, eight per cell, with all known-answer checks passing. No speedup threshold or Lottery qualification is claimed.

## Building and replay

From the repository root on a machine with nvcc and its supported host compiler:

~~~sh
nvcc -O3 -std=c++17 -arch=sm_90 kv_gather/bench.cu -o kv-gather
./kv-gather --self-test
~~~

The self-test executes the shared gather and dequantization logic on the CPU with small deterministic fixtures that cross block boundaries. It compares every K/V element with the generated logical reference. It needs the CUDA toolkit for compilation and can run without a CUDA device. For a future Hopper acquisition, expose a single GPU and run `bash kv_gather/run.sh NEW_BUNDLE_DIR`. Replay with `python kv_gather/verify.py NEW_BUNDLE_DIR`. The shell runner prints JSON summaries after verifying the bundle. Retain the source revision, source hashes and raw timings with the summaries.

Interpretation: a shuffled layout relocates whole blocks. A 512-token window can fit within one large block, so even the scattered layout can have long contiguous runs. Compare each cell using the same logical requests. This microbenchmark includes gather, unpack, rescale and output materialization; model quality, attention arithmetic and serving latency require separate measurements.
