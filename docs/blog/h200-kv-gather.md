# When does packed INT4 make H200 KV gather faster?

At batch 128, packed INT4 produced the same dense FP16 keys and values faster in all four matched comparisons. The largest gain came with 8-token scattered blocks: FP16 took 0.788 ns per gathered row and INT4 took 0.707, a 1.11× speedup including dequantization. At batch 32 the same layout reversed the result: 0.934 ns for FP16 and 1.007 for INT4.

![FP16 and INT4 median ns per gathered token with eight-launch ranges for both layouts and block sizes at batches 32 and 128](h200-kv-gather.png)

Each point divides a kernel's CUDA-event duration by the number of gathered rows. A request collects 512 rows per sequence, so a launch produces 16,384 rows at batch 32 and 65,536 at batch 128. Sub-nanosecond values describe aggregate throughput across those rows. Whiskers show the fastest and slowest of eight measured launches following one warm-up. At batch 128 even the slowest INT4 repeat finished faster per row than the fastest FP16 repeat in each matched condition. At batch 32 the ranges overlapped in all four pairs. These ranges describe repeated launches on one allocation. [Medians and raw timings](../../results/kv-gather/)

## Where the fourfold reduction goes

Each row has 128 key elements and 128 value elements. Switching their storage from FP16 to packed INT4 cuts input payload from 512 to 128 bytes. The INT4 kernel also reads two FP16 scales, unpacks signed nibbles and rescales every output element. Both paths read the same request and block indices and write 512 bytes of dense FP16 output. Counting those fields once per row brings logical traffic to 1,032 bytes for FP16 and 652 for INT4, a 37% reduction. This accounting explains why fourfold input compression alone gives little basis for predicting a fourfold speedup. Physical DRAM transactions and time spent in each operation were unmeasured. [Frozen workload and byte accounting](../../kv_gather/PROTOCOL.md)

## What scattering changes

The shuffled table relocates whole blocks and preserves token order within each one. A 512-row window spans at least 64 blocks of eight tokens, but can fit inside a single 4,096-token block. At batch 128 the INT4 speedups were 1.10× contiguous and 1.11× scattered with small blocks, falling to 1.04× and 1.03× with large blocks. The batch-32 small-block INT4 median increased 8.1% when blocks were scattered; scattering changed each of the other matched format/layout medians by less than 2% in magnitude. Layout, batch and format all matter when quoting a result.

All 144 launches, including warm-ups, matched the logical CPU reference bit for bit. The generated inputs are exactly representable by both paths. Quantization error on a model, attention arithmetic and end-to-end generation were outside the experiment. The same requests were reused in a fixed cell order; a second allocation would help establish how well these timing differences reproduce. [Verified bundle](../../results/kv-gather/evidence/) · [Replay guide](../kv-gather.md)

## What replicated on a second H200?

The batch-128 result held on a second H200 in Montréal. With scattered 8-token blocks, FP16 and INT4 measured 0.811 and 0.720 ns per gathered row on GPU 2, compared with 0.788 and 0.707 on GPU 1. That is a 1.125× and 1.114× INT4 speedup, respectively. Contiguous placement gave a similar gain. With 4,096-token blocks the gain shrank to 1.030–1.045× across both GPUs and layouts.

![Two H200s by row and batches 32 and 128 by column. Each panel compares FP16 and dequantizing INT4 at both block sizes and layouts in ns per gathered row.](h200-kv-gather-replication.png)

All panels share a vertical scale. Points are medians and whiskers span eight timed launches within each condition. The first run was restricted to North Carolina or Georgia; the second was placed in CA-MTL-3. Both used the same frozen source, reported driver 595.112.07, and checked every output against the CPU oracle. The 288 launches across both runs include 32 warm-ups. [First verified bundle](../../results/kv-gather/evidence/) · [Second verified bundle](../../results/kv-gather-replica/evidence/)

Batch 32 gave a different answer depending on the placement and layout. For scattered 8-token blocks, INT4 was slower on GPU 1 (1.007 versus 0.934 ns/token) and tied FP16 to three decimal places on GPU 2 (0.927 each). For contiguous 4,096-token blocks the ratio changed direction, from 0.993× to 1.041×. Reporting one average speedup across batches would hide both outcomes.

The repeatable finding is specific: at batch 128, all eight within-device comparisons favored INT4, including its scale reads, unpacking and dense FP16 writes. Both devices showed larger gains with 8-token blocks. These repeated synthetic gathers in fixed condition order establish a kernel-level result on two GPUs. Measuring the effect on model decode requires an attention or serving workload. [Full timing and speedup table](../../results/kv-gather-replica/) · [Replay instructions](../kv-gather.md#two-gpu-comparison)

## Does the batch-128 advantage carry over to B300?

On one B300 SXM6 AC, the answer was a practical tie. Consider the configuration where INT4 helped both H200s most: batch 128 with scattered 8-token blocks. The first H200 went from 0.788 to 0.707 ns/token when switching from FP16 to INT4, and the second went from 0.811 to 0.720. The B300 already took 0.609 with FP16 and measured 0.609 with INT4. The B300 had the lowest median for **both** formats in all four batch-128 cells.

![FP16 and INT4 gather time in ns per KV row, with H200 1, H200 2 and B300 in rows and batches 32 and 128 in columns. Each panel shows both layouts and both block sizes.](b300-h200-kv-gather.png)

Points are medians and whiskers span eight timed launches after warm-up. All six panels share a vertical scale. Across the four batch-128 pairs on B300, the FP16-to-INT4 median time ratio ranged from 1.000× to 1.002× to three decimals. The eight-launch ranges overlapped in every pair. The tie describes the medians: for contiguous 4,096-token blocks, one FP16 timing reached 1.031 ns/token even though the median was 0.609. At batch 32, contiguous placement favored FP16 for both block sizes, while scattered placement slightly favored INT4. All four batch-32 repeat ranges overlapped too. [Timing table and repeat ranges](../../results/kv-gather-b300/)

### Why smaller input can produce the same gather time

Both paths gather the same 65,536 rows per batch-128 launch and materialize 32 MiB of dense FP16 output. Packing reduces the input payload per launch from 32 MiB to 8 MiB, but INT4 also reads scales and unpacks and rescales the values. The clock covers that entire kernel. On B300 the input reduction delivered essentially no net change in median elapsed time. A shared cost such as output writes could limit the gain, or dequantization could offset part of it. This run collected neither physical DRAM byte counts nor instruction-level timing, so it cannot distinguish those mechanisms.

All three runs used matching kernel and protocol source hashes and driver 595.112.07. The H200s were compiled for sm_90 and the B300 for sm_103. These repeated synthetic gathers measure time per materialized KV row on two H200 allocations and one B300 allocation. [H200 #1 evidence](../../results/kv-gather/evidence/) · [H200 #2 evidence](../../results/kv-gather-replica/evidence/) · [B300 evidence](../../results/kv-gather-b300/evidence/)

## Four-GPU timing audit

Was the second B300 slower because of one unusually long launch? At batch 32, even its fastest measured launch in each condition took longer than the first B300's slowest launch in the same condition. The eight cell medians were **27.8–41.1% higher**. At batch 128 the gap narrowed to **5.3–16.2%**, with considerable movement inside individual conditions.

Each panel below shows all eight measured launches for each GPU, left to right. Panels follow the acquisition order: read each row from FP16 to INT4, then move down. Batch 32 ran first. Each batch has its own vertical scale, shared across its eight panels. The warm-up for each condition is excluded. Lines connect successive measurements on the same GPU; matching repeat positions across placements gives an ordinal comparison across separate runs.

![Batch 32, all eight launches per condition for both H200s and B300s. B300 #2 stays above B300 #1 in every panel.](kv-repeat-batch-32.png)

![Batch 128, all eight launches per condition for both H200s and B300s. B300 #2 generally moves down toward the other B300 as repeats progress.](kv-repeat-batch-128.png)

### What persisted after the early launches?

| Observation comparing B300 #2 with B300 #1 | Batch 32 | Batch 128 |
|---|---:|---:|
| Higher time at the same repeat position | 64/64 | 63/64 |
| Conditions with all eight B300 #2 times above all eight B300 #1 times | 8/8 | 4/8 |
| Extra kernel time, range of differences between cell medians | 4.29–5.89 µs | 2.13–6.45 µs |
| Extra kernel time using only repeats 5–8 | 4.26–5.78 µs | 1.26–4.14 µs |

At batch 128 the latter-four median on B300 #2 was lower than the first-four median in **every condition**, by 5.7–12.4%. The median of those eight percentage changes was −9.7%. The other three GPUs' median changes were all within 0.3% of zero at that batch. This repeated within-condition speedup explains why retaining the early launches enlarges the measured gap. It leaves a persistent difference even in repeats 5–8. At batch 32 the second B300's median within-condition change was −3.9%, and the absolute gap to the first B300 barely changed when the early half was excluded.

Dropping repeat 1, or independently dropping each GPU's slowest launch, also left the second B300 slower in every cell. The two H200s retained lower batch-128 medians for INT4 in all matched conditions. The first B300's FP16 and INT4 medians were nearly equal, while the second B300 favored different formats in different conditions. [Four-GPU median table](../../results/kv-gather-b300-replica/)

### What the archive can explain

Both B300s used the same benchmark and protocol hashes, native sm_103 build target, CUDA compiler 13.0.88 and driver 595.112.07. The event window covers the gather kernel. The destination poison, CPU copy-back and reference check are outside the window, and they separate successive launches. Placement-specific clock or power behavior is a possible explanation for the changing times. These bundles contain no synchronized SM or memory clocks, power, thermal, utilization or co-tenant measurements to test it. Fixed condition order also confounds elapsed run time with batch and workload. The evidence supports a persistent placement difference plus an early-repeat effect at batch 128; its physical cause remains unresolved.

[H200 #1 bundle](../../results/kv-gather/evidence/) · [H200 #2 bundle](../../results/kv-gather-replica/evidence/) · [B300 #1 bundle](../../results/kv-gather-b300/evidence/) · [B300 #2 bundle](../../results/kv-gather-b300-replica/evidence/)

## Balanced B300 diagnostic

At batch 32 with scattered 4,096-token blocks, a single-launch window gave INT4 a 1.070× speedup. With 256 consecutive launches per window, FP16 and INT4 both took 0.621 ns per gathered row. The same pattern held across layouts: at batch 32 the single-window FP16/INT4 time ratios spanned 0.969–1.070, while grouped ratios spanned 0.998–1.001. At batch 128, grouped ratios were 1.000–1.005. The format difference was small compared with the change caused by grouping.

![Single and grouped FP16 and INT4 ns per gathered row across batches, layouts and block sizes, with observed repeat ranges](b300-kv-diagnostic.png)

Each marker is the median of eight windows after warm-up. Whiskers span the minimum and maximum. Grouped times divide the event duration by 256 launches and by the gathered rows per launch. Those 256 kernels reuse the same requests and destination. Grouping changes launch spacing, cache reuse and the share of startup costs in the measurement. The measured difference includes all three effects. [Full timing table](../../results/kv-diagnostic/)

### Did the second format get an advantage?

Both formats stayed resident. FP16 ran first in four measured rounds and INT4 ran first in the other four. The order of the single and grouped windows also rotated. For each format, batch, layout and block size, we divided its median time when second by its median time when first. Across those 16 ratios, the single-launch median was 0.999, with individual ratios from 0.970 to 1.047. Grouped windows gave a median of 1.000 and a range of 0.999–1.000 at three decimals. The single-window order effects varied in direction, and grouped timings showed little sensitivity to order on this allocation.

### Did device behavior change over the sweep?

A 256 MiB device-to-device COPY bracketed the gather experiment. The single-transfer median was 5,422 GB/s before and 5,405 after. With 32 transfers per window it was 6,435 GB/s before and 6,441 after. These effective read-plus-write rates differed by less than 0.4% across the sweep for each control. That supports comparable COPY throughput at the two observation points.

NVML snapshots before and after measured windows recorded 2,032 MHz SM, 3,996 MHz memory, GPU temperature of 28–31 °C, HBM temperature of 28–29 °C and board power of 199.5–283.8 W. These readings cannot resolve power or clock excursions within a microsecond-scale launch. The run supports a sustained FP16/INT4 near-tie on this B300. It cannot establish the cause of the earlier placement gap. [Verified diagnostic bundle](../../results/kv-diagnostic/evidence/) · [Replay guide](../kv-gather.md#balanced-b300-diagnostic)
