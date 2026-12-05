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
