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
