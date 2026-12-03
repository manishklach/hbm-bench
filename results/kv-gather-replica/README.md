# KV gather replication on a second H200

Runpod placed this allocation in CA-MTL-3. The first acquisition was restricted to US-NC-1 or US-GA-2, so the placements are geographically distinct. Both runs report NVIDIA H200, driver 595.112.07 and 143,771 MiB memory. Both used the frozen source at 8c386c4. Source hashes and both inventories were checked locally. All 144 launches per allocation passed the CPU-reference check.

Values below are medians of eight measured launches in ns per gathered KV row. Speedup divides the FP16 median by the INT4 median within the same allocation and layout. One warm-up per cell is excluded. The kernels materialize identical dense FP16 outputs and the INT4 timing includes unpacking and scale reads.

| Batch | Tokens/block | Layout | First FP16 | First INT4 | First speedup | Second FP16 | Second INT4 | Second speedup |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | 8 | contiguous | 0.936 | 0.932 | 1.004x | 0.991 | 0.922 | 1.075x |
| 32 | 8 | scattered | 0.934 | 1.007 | 0.927x | 0.927 | 0.927 | 1.000x |
| 32 | 4096 | contiguous | 0.945 | 0.952 | 0.993x | 0.966 | 0.928 | 1.041x |
| 32 | 4096 | scattered | 0.932 | 0.936 | 0.996x | 0.922 | 0.929 | 0.993x |
| 128 | 8 | contiguous | 0.779 | 0.708 | 1.100x | 0.803 | 0.719 | 1.117x |
| 128 | 8 | scattered | 0.788 | 0.707 | 1.114x | 0.811 | 0.720 | 1.125x |
| 128 | 4096 | contiguous | 0.713 | 0.689 | 1.035x | 0.721 | 0.693 | 1.040x |
| 128 | 4096 | scattered | 0.712 | 0.691 | 1.030x | 0.725 | 0.694 | 1.045x |

At batch 128 the lower INT4 median replicated for every block size and layout. Both devices showed the largest gain with small blocks. At batch 32 the original scattered small-block slowdown became a tie to three decimals, and the contiguous large-block comparison changed direction. These are repeated synthetic gather requests on two allocations in fixed condition order; the ratios do not measure end-to-end decode.

[First evidence](../kv-gather/evidence/) | [Second evidence](evidence/) | [Second medians and repeat ranges](summary.json) | [Protocol](../../kv_gather/PROTOCOL.md). Replay via python kv_gather/verify.py results/kv-gather-replica/evidence.
