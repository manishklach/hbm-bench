# When a returning agent finds its prefix

With twelve sessions sharing 2 MiB of GPU cache, only four of 48 returning turns found their entire prefix. Adding 16 MiB of pinned host cache raised that count to 36. Four prefixes were immediately GPU-ready in both runs. The gain came from 32 turns that could restore missing blocks from RAM and skip recomputing the prefix.

![Six panels comparing full-prefix and GPU-ready hit rates, total prior tokens recomputed and median resumed TTFT across six GPU and host budgets for four and twelve sessions](../../results/agent-cache-h200/capacity.png)

Each capacity label gives GPU MiB first and pinned host MiB second. The hit-rate denominator is returning turns: 16 for the four-session trace and 48 for the twelve-session trace. A full-prefix hit requires every prior token to have reusable KV across the two tiers. A GPU-ready hit requires all those blocks on the device. Partial reuse saves work even when a turn misses the full-prefix criterion. Fresh tool-result tokens are excluded from both hit rates and recomputation counts. [Verified per-turn JSON](../../results/agent-cache-h200/report.json)

## How many tokens did retention save?

On the twelve-session trace, 2 MiB of GPU cache alone left 64,256 prior tokens to recompute. Adding 16 MiB on the host reduced that to 15,104. Median resumed time to first token (TTFT) fell from 3.142 to 0.788 ms. At the intermediate 2/4 MiB budget, 14 of 48 turns had full hits and 35.47% of prior tokens were reused. Turn-level and token-level rates weight long sessions differently.

The four-session trace put less pressure on the same 2/4 MiB budget. Thirteen of 16 turns had full hits, 93.18% of prior tokens were reused, and only 1,536 prior tokens were recomputed. The recomputation panels show totals for each complete trace, so the twelve-session panel also includes three times as many returning turns.

## How to read the timing

One H200 executed the seeded traces serially in virtual tool-return order. Initial prefixes were 512, 1,024 or 2,048 tokens, and each return appended 256 fresh tokens. TTFT spans lookup, any host restore, suffix recomputation, new-input processing and delivery of the greedy token to the host. The timed interval excludes the tool wait, serving queues and cache maintenance after delivery. The budgets constrain KV retained between turns.

Each trace ran once per configuration with a small two-layer decoder. All 384 measured tokens matched the full-recomputation reference. The offline verifier reconstructs both tier lists and checks the recorded hit counts per turn. These hit rates describe the supplied return order and retention policy. Small TTFT differences between configurations need repeated timing before interpretation. [Replay instructions](../suite.md#replay-the-h200-agentic-cache-traces) · [Trace generator and decoder](../../agent_cache/replay.py)
## Partial-prefix reuse on H200 and B300 SXM6 AC

A returning agent can recover the beginning of a conversation from cache and still need to recompute its suffix. Across six GPU/host cache budgets, this happened on 16 of 288 twelve-session observations and 5 of 96 four-session observations. A turn counts once per budget. Both GPUs agreed on the number of prior tokens available at every return. [Verified H200 trace](../../results/agent-cache-h200/report.json) · [Verified B300 SXM6 AC trace](../../results/agent-cache-b300/report.json)

![Partial-hit counts by prefix length, mean tokens saved per turn by cache budget, and individual TTFTs with class medians on H200 and B300, split by session count](../../results/agent-cache-partial/partial-prefix.png)

### Which prefix lengths had partial hits?

At 2,560 prior tokens, three of 24 twelve-session observations were partial hits. At 2,816 tokens, two of 24 were partial. The top panels show the counts at each of the ten observed lengths, including zeros. They pool the same underlying turns across budgets. A length with one extra partial hit can visibly move the curve, especially in the four-session trace. [Counts by exact prefix length](../../results/agent-cache-partial/prefix-length.csv)

### How much recomputation did retention save?

Each reusable block saves 256 prior tokens. The middle panels average savings over every return, including misses, and exclude the 256 fresh tokens appended on each turn. With twelve sessions sharing 2 MiB of GPU cache, each return saved 240 prior tokens on average. Adding 4 MiB of pinned host cache raised the mean to 560; adding 16 MiB instead raised it to 1,264. The same 2/4 MiB budget saved 1,312 tokens per return in the four-session trace. [Totals and means by budget](../../results/agent-cache-partial/tokens-saved.csv)

### How long did a partial hit take?

| Sessions | Outcome | Observations per GPU | H200 median TTFT | B300 SXM6 AC median TTFT |
|---:|---|---:|---:|---:|
| 4 | Full | 65 | 0.589 ms | 0.519 ms |
| 4 | Partial | 5 | 1.565 ms | 1.414 ms |
| 4 | Miss | 26 | 2.792 ms | 2.520 ms |
| 12 | Full | 127 | 0.595 ms | 0.530 ms |
| 12 | Partial | 16 | 2.593 ms | 1.849 ms |
| 12 | Miss | 145 | 3.382 ms | 2.567 ms |

A full hit can include a host restore. A partial hit requires recomputation from the first missing block onward. In both traces its median time to first token fell between the full-hit and miss medians. The bottom panels show the spread behind those medians. Prefix lengths and cache budgets differ across classes, and each GPU contributed one placement. These timings describe the observed returns. [Timing ranges](../../results/agent-cache-partial/ttft.csv) · [Offline replay](../suite.md#replay-partial-prefix-results)

## When twelve agents share the same starting prefix

At 4,096 initial tokens, sharing reduced median resumed time to first token from 9.533 to 1.442 ms on the H200. Yet only 19 of the 48 shared returns recovered their entire history. The other 29 recovered a partial prefix, enough to avoid substantial recomputation. [Verified per-request JSON](../../results/shared-prefix-h200/report.json)

![Private and shared prefixes at 512, 1K, 2K and 4K tokens. Six panels compare full hits, any reuse, cross-session hits, total and cross-session tokens saved, and resumed TTFT.](../../results/shared-prefix-h200/returning-turns.png)

Each bar covers 48 returning turns: four per session. Each pair used the same return order, fresh suffix tokens, 2 MiB GPU budget and 4 MiB pinned host budget. The shared arm gave all twelve sessions identical initial tokens; the private arm generated a separate prefix for each session. Both arms began with empty retained tiers. The first requests are counted separately in the [complete results table](../../results/shared-prefix-h200/README.md).

| Initial tokens | Full hits, private → shared | Mean tokens saved per return, private → shared | Median resumed TTFT, private → shared |
|---:|---:|---:|---:|
| 512 | 26 → 32 | 677 → 960 | 0.649 → 0.521 ms |
| 1,024 | 20 → 28 | 843 → 1,445 | 2.585 → 0.560 ms |
| 2,048 | 17 → 26 | 1,040 → 2,448 | 4.516 → 0.714 ms |
| 4,096 | 11 → 19 | 1,312 → 4,379 | 9.533 → 1.442 ms |

**What crossed session boundaries?** At every length, 37/48 shared returns reused at least one block last touched by another session. Private prefixes yielded zero such returns. The frequency stayed constant while the amount reused grew: cross-session blocks contributed 395 tokens per return at 512 and 3,157 at 4,096. Total savings can exceed the initial prefix length because the reusable history also includes earlier turns.

TTFT includes host lookup, any host-to-device restores, recomputation, processing the fresh 256 tokens and delivering the greedy token to the host. One H200 ran each synthetic trace once. The table describes this schedule and retention budget. [Verification and graph reproduction](../suite.md#replay-shared-and-private-prefixes-on-h200)

## Shared prefixes on B300 SXM6 AC and H200

At 4,096 initial tokens, sharing reduced median resumed time to first token from 9.406 to 1.495 ms on B300 and from 9.533 to 1.442 ms on H200. The policy made the same decisions in both replays: all 48 shared returns found reusable KV, and 19 recovered their full prior history. The other 29 still benefited from partial reuse. [B300 trace](../../results/shared-prefix-b300/report.json) · [H200 trace](../../results/shared-prefix-h200/report.json)

![Full-prefix hit rate and mean tokens saved for both devices, with matched-scale TTFT panels for H200 and B300. Each panel compares private and shared prefixes at four lengths.](../../results/shared-prefix-b300/paired-returns.png)

Each pair below reads **private → shared**. Hit counts and savings are shown once because the per-turn block counts matched across GPUs. Each median covers 48 returns.

| Initial tokens | Full hits / 48 | Mean tokens saved / return | H200 TTFT (ms) | B300 TTFT (ms) |
|---:|---:|---:|---:|---:|
| 512 | 26 → 32 | 677 → 960 | 0.649 → 0.521 | 0.708 → 0.534 |
| 1,024 | 20 → 28 | 843 → 1,445 | 2.585 → 0.560 | 2.493 → 0.572 |
| 2,048 | 17 → 26 | 1,040 → 2,448 | 4.516 → 0.714 | 4.557 → 0.666 |
| 4,096 | 11 → 19 | 1,312 → 4,379 | 9.533 → 1.442 | 9.406 → 1.495 |

At every length, 37/48 shared returns used at least one block last touched by another session. Private prefixes yielded zero such returns. What grew with prefix length was the amount of cross-session work saved: from 395 to 3,157 tokens per return. The 4,379 total also includes reusable session history accumulated after the initial 4,096 tokens.

Twelve synthetic sessions shared 2 MiB of GPU KV and 4 MiB of pinned host KV. Both devices used the same benchmark source and PyTorch build. TTFT spans lookup, host restores, suffix processing and delivery of the greedy token. One placement and one trace per arm support the cross-device replication of the sharing benefit; small timing differences between devices need repeated placements. [Complete results including initial requests](../../results/shared-prefix-b300/README.md)

## How the KV budget changes the benefit of sharing on H200

At a 4,096-token starting prefix and 2 MiB of GPU cache, neither layout ever recovered the entire history on return. Yet every shared return reused some KV. Sharing raised mean savings from 469 to 2,048 tokens per return and lowered median resumed TTFT from 9.804 to 6.612 ms. A full-hit rate of zero concealed most of the difference between the two layouts.

### Full and partial reuse

![Percentage of returning turns with a full-prefix hit, private and shared, across six tier budgets and four prefix lengths](../../results/shared-budget-h200/sweep-full.png)

![Percentage of returning turns reusing at least one prior block for the same budgets and lengths](../../results/shared-budget-h200/sweep-any.png)

Each cell represents 48 returning turns from twelve sessions. Both GPU and pinned host memory count toward a full hit. With 2 MiB on the GPU and 16 MiB on the host, shared prefixes had 48 full hits at every starting length. Private-prefix full hits fell from 48 to 42, 26 and 22 as the prefix grew from 512 to 4,096 tokens. At 32/32 MiB both layouts retained the full history on every return.

### Tokens saved and latency

![Mean prior tokens saved per returning turn across all paired cells](../../results/shared-budget-h200/sweep-tokens.png)

![Median resumed TTFT in milliseconds across all paired cells](../../results/shared-budget-h200/sweep-ttft.png)

The 4K case at 2/4 MiB illustrates the transition. Full hits increased from 11 to 19 with sharing, and mean tokens saved increased from 1,312 to 4,379. Prior history includes earlier turns, so savings can exceed the starting prefix length. Median TTFT fell from 9.289 to 1.436 ms. With the GPU budget held at 2 MiB and host capacity increased to 16 MiB, shared TTFT fell further to 0.851 ms.

The no-retention control saved zero tokens throughout. At the opposite extreme, the 32/32 MiB arms saved identical numbers of tokens at each length. TTFT includes lookup, restoration, fresh input and token delivery as well as recomputation. Each cell ran once on one H200; small timing gaps alone cannot establish a hardware or policy advantage. [Exact counts and six verified JSON reports](../../results/shared-budget-h200/README.md) · [Replay instructions](../suite.md#replay-the-six-budget-h200-prefix-sweep)

## Six cache budgets on B300 SXM6 AC and H200

With a 4,096-token prefix, 2 MiB of GPU KV and no host retention, neither layout achieved a full hit on either GPU. Sharing still raised the number of returns with some reusable KV from 11 to 48 out of 48. Mean savings rose from 469 to 2,048 prior tokens per return. On B300 that reduced median resumed TTFT from 9.942 to 6.874 ms; on H200 it fell from 9.804 to 6.612 ms.

### Where the working set fits

All 2,880 paired request records agreed on retained and recomputed block counts. The following three figures therefore describe **both GPUs**. Each row is a GPU/host retention budget in MiB. Each column is an initial prefix length. The denominator is 48 returning turns per cell, excluding the twelve initial requests.

![Full-prefix hit percentages for both GPUs by budget, prefix length and layout](../../results/shared-budget-h200/sweep-full.png)

![Percentage of returns with any prefix reuse for both GPUs](../../results/shared-budget-h200/sweep-any.png)

![Mean prior tokens saved per returning turn for both GPUs](../../results/shared-budget-h200/sweep-tokens.png)

Holding GPU KV at 2 MiB and adding 16 MiB of pinned host capacity brought shared full hits to 48/48 at every length. Private full hits were 48, 42, 26 and 22 at 512, 1,024, 2,048 and 4,096 tokens. At the 32/32 MiB budget both layouts retained every returning prefix, so sharing saved no additional recomputation. Savings include earlier turns and can exceed the starting prefix length.

### How reuse changed resumed latency

![Four heatmaps on one scale comparing private and shared median resumed TTFT on H200 and B300 across six budgets and four lengths](../../results/shared-budget-b300/paired-ttft.png)

With a 4K prefix and the intermediate 2/4 MiB budget, full hits increased from 11/48 to 19/48 and mean tokens saved from 1,312 to 4,379 on both devices. Median resumed TTFT fell from 9.475 to 1.496 ms on B300 and from 9.289 to 1.436 ms on H200. The same seeded decoder, twelve-session schedule and PyTorch build ran on one placement per GPU. TTFT includes host lookup, any restore, suffix computation and token delivery. Small cross-device differences describe these two placements. [Complete paired table](../../results/shared-budget-b300/README.md) · [Twelve verified JSON reports and reproduction commands](../suite.md#compare-the-six-budget-sweeps)

## Which returns set the latency tail on H200 and B300?

At a 4,096-token starting prefix with 2 MiB of GPU KV and 4 MiB of pinned host KV, sharing reduced p95 resumed TTFT from 11.339 to 3.564 ms on H200 and from 11.553 to 3.699 ms on B300 SXM6 AC. The composition of the tail changed on both devices. The private arm had 31 complete misses among 48 returns; the shared arm had zero. Its slowest return still had to recompute part of its prefix.

![Returning-turn p50, p95 and empirical p99 on H200 and B300 for four prefix lengths. Rows separate all returns, full hits, partial hits and misses. Each panel labels private and shared counts.](../../results/shared-budget-tails/tails-2-4.png)

Each column fixes the initial prefix length. Each row selects a hit class and uses the same vertical scale across lengths. The two counts above each panel give private and shared returns **per GPU**. A blank series means zero observations. For example, the 4K partial-hit panel contains six private and 29 shared returns. Their p95 values were 9.323 and 3.574 ms on H200, and 9.502 and 3.708 ms on B300. Those groups include different turns, so their difference combines timing and class membership.

| 4K layout | Returns per GPU | H200 p50 / p95 / p99 (ms) | B300 p50 / p95 / p99 (ms) |
|---|---:|---:|---:|
| Private | 48 | 9.273 / 11.339 / 11.395 | 9.473 / 11.553 / 11.659 |
| Shared | 48 | 1.434 / 3.564 / 3.591 | 1.495 / 3.699 / 3.717 |

**How much evidence is in p99?** Nearest rank selects observations 24, 46 and 48 for p50, p95 and p99 in a group of 48. Every nonempty group in this sweep has at most 48 returns, so every plotted p99 equals the observed maximum. The twelve synthetic sessions ran on one placement per device. The CSV preserves empty groups and their counts so readers can distinguish missing observations from measured latency. [Verified CSV](../../results/shared-budget-tails/resumed-ttft.csv) · [Figures for all six budgets and replay commands](../suite.md#replay-resumed-ttft-percentiles)

## A longer H200 trial at 4K

Sharing the 4,096-token starting prefix reduced overall p99 resumed time to first token from **10.227 to 3.354 ms** in this trial. The earlier sweep had 48 returning turns per arm. Here, 256 synthetic sessions each returned four times, giving 1,024 returns per arm at the same 2 MiB GPU / 4 MiB pinned host budget. The nearest-rank p99 is the 1,014th ordered observation, with ten observations above that rank. [Verified per-request JSON](../../results/long-tail-h200/report.json)

![Four panels show private and shared p50, p95 and p99 TTFT for all returns, full hits, partial hits and misses, with counts per arm. Shared misses have zero observations.](../../results/long-tail-h200/hit-class-tails.png)

| Hit class | Private returns | Private p50 / p95 / p99 (ms) | Shared returns | Shared p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---:|
| All | 1,024 | 8.863 / 10.180 / 10.227 | 1,024 | 1.991 / 3.339 / 3.354 |
| Full | 3 | 0.843 / 0.892 / 0.892 | 31 | 0.767 / 0.840 / 0.841 |
| Partial | 14 | 8.378 / 9.135 / 9.135 | 993 | 2.049 / 3.340 / 3.354 |
| Miss | 1,007 | 8.960 / 10.181 / 10.227 | 0 | — |

### What the partial hits retained

A partial hit recovers the consecutive KV blocks at the beginning of the prior history. The decoder recomputes the suffix from the first missing block onward before processing the fresh input. Of the 993 shared partial hits, **981 recovered exactly 16 blocks**. At 256 tokens per block, that is the entire 4,096-token starting prefix. Those turns still lacked some later session history, so they counted as partial hits. The other twelve shared partial hits recovered 17–19 blocks. The fourteen private partial hits recovered just 3–7 blocks each.

This distinction explains why the same “partial” label covers very different amounts of work. It also helps interpret the overall tail: 1,007 private returns missed completely, while every shared return reused at least the common prefix. The two class-conditional latency distributions describe different sets of turns.

The private full and partial classes have only three and fourteen observations respectively; their p99 is the observed maximum. The arms ran once on one H200 with private first. The larger overall sample resolves the upper tail within this trace, while variation across placements remains unmeasured. [Replay instructions](../suite.md#replay-the-long-h200-tail-trial)

## Long 4K tail replication on B300 SXM6 AC and H200

On B300 SXM6 AC, sharing the initial 4,096 tokens reduced p99 resumed time to first token (TTFT) from **11.939 to 3.849 ms**. On H200 it fell from **10.227 to 3.354 ms**. In both placements the upper tail changed for the same practical reason: almost every private return had to rebuild its whole prefix, while every shared return could recover at least its common starting context. [Verified B300 JSON](../../results/long-tail-b300/report.json) · [Verified H200 JSON](../../results/long-tail-h200/report.json)

![Percentiles of resumed TTFT by hit class, H200 on the left and B300 on the right. Each panel gives private and shared counts. Shared misses have no observations.](../../results/long-tail-b300/paired-hit-class-tails.png)

Columns share a vertical scale within each row. The full-hit row has a finer scale so its sub-millisecond timings remain legible. Counts are returns per layout on each GPU. The twelve-session sweep earlier in this article had 48 returns per arm; this trial measured 1,024.

### What was paired

Each GPU ran the same seeded decoder, PyTorch build, session schedule and fresh suffix tokens. The 256 sessions each issued an initial request and four returns. Both layouts retained 2 MiB of GPU KV and 4 MiB of pinned host KV. Shared sessions began with the same prefix; private sessions began with independent prefixes. The verifier matched the tier and recomputation counts on all 2,560 requests per placement. The percentile calculation excludes the 512 initial requests and times host lookup through delivery of the first greedy token.

| Layout | Hit class | Returns | Sessions | H200 p50 / p95 / p99 ms | B300 p50 / p95 / p99 ms |
|---|---|---:|---:|---:|---:|
| Private | all | 1024 | 256 | 8.863 / 10.180 / 10.227 | 10.425 / 11.761 / 11.939 |
| Private | full | 3 | 3 | 0.843 / 0.892 / 0.892 | 0.962 / 0.979 / 0.979 |
| Private | partial | 14 | 14 | 8.378 / 9.135 / 9.135 | 9.403 / 10.472 / 10.472 |
| Private | miss | 1007 | 256 | 8.960 / 10.181 / 10.227 | 10.458 / 11.768 / 11.939 |
| Shared | all | 1024 | 256 | 1.991 / 3.339 / 3.354 | 2.282 / 3.723 / 3.849 |
| Shared | full | 31 | 28 | 0.767 / 0.840 / 0.841 | 0.864 / 0.988 / 0.994 |
| Shared | partial | 993 | 256 | 2.049 / 3.340 / 3.354 | 2.425 / 3.724 / 3.850 |
| Shared | miss | 0 | 0 | — | — |

### Why a partial hit mattered at p99

The cache restores consecutive blocks from the start of the prior history. Once a block is missing, the decoder recomputes the remaining suffix. Among the 993 shared partial hits, 981 recovered exactly 16 blocks. At 256 tokens per block, those returns retained the entire 4K common prefix and still needed to rebuild later session history. The 14 private partial hits recovered only three to seven blocks each. This difference in recovered work helps explain why partial-hit p99 on B300 was 3.850 ms with sharing and 10.472 ms with private prefixes. The two groups contain different turns.

A shared miss has no latency estimate because its sample count is zero. For the private full-hit and partial-hit groups, nearest-rank p99 selects the single slowest return among three and fourteen observations respectively. Overall p99 has a different interpretation: it selects rank 1,014 of 1,024, with ten observations above that rank. Compute the overall percentile from the pooled returns; averaging the class percentiles would give a different statistic.

The observed p99 savings were **8.090 ms on B300** and **6.873 ms on H200**. Each GPU contributed one placement and ran the private arm first. The consistent reduction supports the benefit of sharing for this workload; attributing the difference between placements to the GPU architecture would require repeated, counterbalanced trials. [Comparison and replay guide](../suite.md#compare-long-4k-tails-on-b300-and-h200)
