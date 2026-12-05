# H200 and B300 resumed TTFT tails

At 4,096 starting tokens with 2 MiB GPU and 4 MiB host retention, sharing eliminated complete misses on this trace (31/48 private, 0/48 shared). On H200 the slowest private return was a miss at 11.395 ms; the slowest shared return was a partial hit at 3.591 ms. B300 showed the same change in hit class, from 11.659 to 3.717 ms.

[Full side-by-side CSV](resumed-ttft.csv) covers six budgets, four initial prefix lengths, both GPUs and both layouts. Each row gives separate private/shared counts and p50, p95 and p99 in milliseconds. Rows marked all include the three disjoint hit classes. The 256 fresh tokens are excluded from the hit classification. Full means all prior blocks were reusable across GPU and host; partial means some; miss means none.

## Length comparison at 2/4 MiB

Each entry gives private → shared empirical p95 resumed TTFT in milliseconds, over 48 returns per arm.

| Initial tokens | H200 | B300 SXM6 AC |
|---:|---:|---:|
| 512 | 3.179 → 2.286 | 3.108 → 2.251 |
| 1,024 | 4.097 → 2.352 | 4.032 → 2.319 |
| 2,048 | 6.189 → 2.572 | 6.142 → 2.626 |
| 4,096 | 11.339 → 3.564 | 11.553 → 3.699 |

## Class comparison at 4K and 2/4 MiB

Triplets are p50 / p95 / p99 in milliseconds. Counts are per GPU.

| Class | Layout | Returns | H200 | B300 SXM6 AC |
|---|---|---:|---:|---:|
| All | Private | 48 | 9.273 / 11.339 / 11.395 | 9.473 / 11.553 / 11.659 |
| All | Shared | 48 | 1.434 / 3.564 / 3.591 | 1.495 / 3.699 / 3.717 |
| Full | Private | 11 | 0.894 / 0.920 / 0.920 | 0.920 / 0.955 / 0.955 |
| Full | Shared | 19 | 0.872 / 1.057 / 1.057 | 0.898 / 0.936 / 0.936 |
| Partial | Private | 6 | 6.345 / 9.323 / 9.323 | 6.628 / 9.502 / 9.502 |
| Partial | Shared | 29 | 2.122 / 3.574 / 3.591 | 2.209 / 3.708 / 3.717 |
| Miss | Private | 31 | 9.895 / 11.357 / 11.395 | 10.057 / 11.569 / 11.659 |
| Miss | Shared | 0 | — | — |

## Interpretation and replay

Use nearest rank (one-based ceiling of n × percentile / 100). For 48 turns p50, p95 and p99 are the 24th, 46th and 48th ordered observations. Earlier suite summaries used the midpoint median for even samples. Every nonempty class has at most 48 observations, making empirical p99 its maximum. At n ≤ 19, p95 is also the maximum. Blank CSV percentiles mean no observations.

Each GPU contributed 2,304 returns from twelve synthetic sessions, replayed across configurations on one placement. No cell meets the extension protocol's proposed p99 gate of 1,000 turns and 100 independent sessions. These values describe observed tails; they do not establish a production SLO. Changing layouts also changes class membership, so class-conditional differences can include a change in which turns were selected.

Run the following from the repository root. The analysis verifies all twelve source bundles and paired policy outcomes before deriving quantiles. The exported counts and quantiles were also cross-checked against the raw nanosecond timings using NumPy's inverted-CDF estimator.

~~~sh
python agent_cache/shared_budget_tails.py
~~~

[H200 archives](../shared-budget-h200/) · [B300 archives](../shared-budget-b300/) · [Protocol](../../docs/kv-measurement-extension.md)
