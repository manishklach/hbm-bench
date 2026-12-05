# Hiding a 4 GiB KV restore inside a tool wait

A returning session on our H200 took 87.398 ms to produce its first token when the decoder had to fetch the prefix on demand. Moving exactly the same bytes before the tool returned brought that median down to 8.633 ms. Keeping the prefix resident gave 8.636 ms. The two copies ran at almost identical rates. Their placement on the request timeline explains the difference. [Verified JSON](../../results/kv-swap-h200/report.json)

![Two panels showing all six trials per mode. On-demand TTFT clusters near 87 ms, while resident and prefetched TTFT cluster near 9 ms. Both restore modes reach roughly 54.5 GB/s. Resident has no transfer.](h200-kv-swap.png)

Each dot is one trial and each horizontal line marks its condition median. The points are spread horizontally for visibility. The resident bandwidth entry is undefined because that condition moves zero bytes.

| Condition | Resumed TTFT | Pinned RAM → GPU |
|---|---:|---:|
| Resident | 8.636 ms | No transfer |
| On demand | 87.398 ms | 54.447 GB/s |
| Prefetch | 8.633 ms | 54.530 GB/s |

## Where the 250 ms goes

The harness pauses for a simulated tool call in all three conditions. The resumed TTFT clock starts when the host marks the tool result ready and ends when the first greedy token reaches the host. A user timing the entire turn would also experience the tool wait.

In the on-demand condition, tool readiness triggers a contiguous pinned-host-to-device copy. At 54.447 GB/s, 4,294,967,296 bytes take about 79 ms to restore. The decode stream waits for the copy event before reading the KV. The difference between the on-demand and resident TTFT medians was 78.762 ms.

Prefetch submits the copy at the start of the wait. The same stream dependency protects decode, but the 250 ms interval gives the copy about 171 ms of headroom. The 0.003 ms difference between the resident and prefetch medians provides no basis for claiming faster decode. A scheduler that learns which session to restore only when the tool returns would have no such head start.

## What was checked

A seeded decoder prefills 32,768 tokens. Its 32 layers each store keys and values for eight heads of width 128 at two bytes per element. Six orderings exercise every permutation of the three conditions. All 18 trials produced token 2648 and matched the reference cache bit for bit. CUDA events timed the restore, and host monotonic timestamps timed the resume. This run used one H200, one session and a preallocated destination. It measures a contiguous restore with no competing traffic. Eviction cost, prediction mistakes and serving queues are outside the timed interval. [Protocol](../../kv_swap/README.md) · [Replay guide](../suite.md#replay-the-h200-kv-swap) · [Acquisition hashes](../../results/kv-swap-h200/swap.sha256)

## How much tool wait hides the copy?

The 250 ms trial left enough time to finish a restore. A second H200 allocation swept shorter waits to find where the copy first disappeared from median resumed TTFT. It used the same 32,768-token FP16 prefix, 4 GiB contiguous pinned snapshot and seeded decoder. Each nominal wait ran as one block with six trials per condition. TTFT starts at actual tool readiness, so it excludes the tool wait itself.

![TTFT and restore bandwidth versus eight tool waits. Prefetch TTFT falls from 86 ms to the resident baseline near 79 ms. Both copy modes stay near 55 GB/s.](h200-kv-wait-sweep.png)

At zero nominal wait, prefetch and on-demand took 86.149 and 86.203 ms respectively. At 40 ms, prefetch took 46.178 ms. Each millisecond available for copying removed about one millisecond from the post-tool wait until the copy finished.

**The crossover falls between the 75 and 79 ms measurements.** At 75 ms, prefetch took 11.311 ms and resident took 8.493 ms, leaving 2.818 ms of exposed latency. At 79 ms both medians rounded to 8.510 ms. A 4,294,967,296-byte transfer at 55.1 decimal GB/s takes about 78 ms, consistent with that crossover. The narrow shaded band brackets the sampled waits. It does not identify an exact threshold. Six repeats on one idle placement leave open how contention or scattered KV blocks would shift it.

On-demand medians stayed between 86.133 and 86.332 ms because the copy began after tool readiness. Both restore modes delivered roughly 55.1 GB/s. Resident has no bandwidth sample because it performs no copy. All 144 trials returned token 2648 and matched the reference cache bit for bit.

**Verified JSON by nominal wait:** [0 ms](../../results/kv-wait-h200/wait-0.json) · [40 ms](../../results/kv-wait-h200/wait-40.json) · [65 ms](../../results/kv-wait-h200/wait-65.json) · [75 ms](../../results/kv-wait-h200/wait-75.json) · [79 ms](../../results/kv-wait-h200/wait-79.json) · [85 ms](../../results/kv-wait-h200/wait-85.json) · [100 ms](../../results/kv-wait-h200/wait-100.json) · [125 ms](../../results/kv-wait-h200/wait-125.json)
