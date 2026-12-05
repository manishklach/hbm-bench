# Returning-agent KV reuse on one H200

With twelve synthetic sessions and 2 MiB of retained GPU KV, four of 48 returning turns had their entire prefix in GPU memory. Adding 16 MiB of pinned host KV kept those same four immediately ready and raised the number of fully reusable prefixes to 36. The remaining twelve turns needed some recomputation. Median resumed TTFT fell from 3.142 to 0.788 ms.

![Full-prefix hit rate, total recomputed prior tokens and median resumed TTFT across six capacity settings for four and twelve sessions](capacity.png)

## Workload and definitions

A deterministic trace orders one initial prompt and four returns per session. Initial prefixes cycle through 512, 1,024 and 2,048 tokens. Each return appends 256 scripted new tokens. Seeded tool intervals of 10, 40, 160 or 640 ms determine return order. The replay executes serially in virtual-time order on one H200 in US-NC-1. The fresh tokens are excluded from the hit-rate denominator. Returns are teacher-forced with fixed token histories across configurations.

A seeded two-layer causal attention decoder projects 128-wide keys and values to FP16. A 256-token block occupies 256 KiB. Chained SHA-256 digests cover each block and its complete preceding token history. The exclusive tiers retain blocks in recency order and favor earlier blocks within a turn. Only the contiguous prefix through the first missing block counts as reusable. A full hit may require a host restore. A GPU-ready hit requires the entire prior prefix on the device. Capacity bounds apply to retained blocks between turns; working buffers and transient cache updates use additional memory.

TTFT measures host lookup, host restores, suffix recomputation, fresh input processing and delivery of the first greedy token to the host. It excludes tool wait, queueing and post-token cache maintenance. All 384 measured return tokens agreed with warmed full recomputation. Each configuration ran once on each trace, so timing differences include execution noise. The seeded decoder and MiB-scale budgets measure this benchmark workload. Production hit rates depend on the actual return trace, model and cache policy.

[Per-turn report](report.json) · [Acquisition hashes](hashes.txt) · [Trace and benchmark](../../agent_cache/replay.py)

~~~sh
python agent_cache/verify.py results/agent-cache-h200
python agent_cache/plot.py
~~~
