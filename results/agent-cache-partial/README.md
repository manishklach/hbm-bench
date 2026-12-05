# Partial-prefix reuse on H200 and B300 SXM6 AC

On the twelve-session trace, 16 of 288 returning-turn observations were partial hits (5.6%). Median resumed TTFT for those turns was 2.593 ms on H200 and 1.849 ms on B300. The four-session trace produced only five partial hits in 96 observations (5.2%). Each observation is one turn under one cache budget. The same underlying turns occur in six budgets, including the zero-cache and large-cache controls.

![Partial hits by exact prefix length, mean tokens saved by GPU and host capacity, and per-turn TTFT with class medians for four and twelve sessions](partial-prefix.png)

**Classification.** Count the contiguous prior tokens available across GPU and pinned host memory at return. A full hit reuses every prior token, a partial hit reuses at least one but fewer than all, and a miss reuses zero. Exclude the 256 fresh tokens. Each reusable block saves 256 tokens of prefix recomputation. The analysis verifies both archives and checks equality of matched per-turn prefix lengths and savings across devices before counting each policy outcome once.

**Prefix length.** Labels give partial hits over all returns at that exact length, pooled over the six budgets within a trace. The archived lengths span 512–2,816 tokens. At 2,560 tokens there were 3/24 partial hits for twelve sessions and 1/6 for four. The sparse groups and repeated turns limit interpretation of any length trend. [Rates and denominators](prefix-length.csv)

**Work saved.** At twelve sessions and 2 MiB of GPU KV, mean savings rose from 240 tokens per returning turn with no host cache to 560 with 4 MiB of host KV and 1,264 with 16 MiB. Means include complete misses. [Counts, totals and means by budget](tokens-saved.csv)

**Latency.** Dots show individual host-measured TTFTs and horizontal marks show medians. The class-specific timings pool budgets within each trace. Prefix length and the mix of budgets differ by class, so the differences describe observed turns rather than a controlled latency penalty. [TTFT counts, medians and ranges](ttft.csv)

[H200 raw JSON](../agent-cache-h200/report.json) · [B300 raw JSON](../agent-cache-b300/report.json) · [Analysis script](../../agent_cache/partial_prefix.py)

Reproduce from the repository root with Python and Matplotlib using `python agent_cache/partial_prefix.py`. This requires no GPU.
