# Running the memory benchmark suite

The suite runs on a user-selected CUDA device or on one CPU thread. It prints one row per working-set size and workload. Select the CPU backend explicitly to measure host memory. CUDA initialization failures stop the run. All reported bandwidth is decimal GB/s; sizes are binary MiB **per array**.

## Build once

Use Python 3.8+, CMake 3.24+, a C++17 compiler and, for the GPU engine, a compatible CUDA toolkit and driver. From the repository root on a CUDA machine:

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release
python hbm.py run --output baseline.json
~~~

For a toolkit-only build specify the target explicitly, e.g. `-DCMAKE_CUDA_ARCHITECTURES=90` for H200 or `103` for B300. For both use `"-DCMAKE_CUDA_ARCHITECTURES=90;103"` with a toolkit that supports both. On Windows run in the x64 Visual Studio developer prompt; add `-G Ninja` if the Visual Studio CUDA build integration is unavailable. Use a fresh build directory when changing generators.

For CPU-only machines:

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHBM_ENABLE_CUDA=OFF
cmake --build build --config Release
python hbm.py run --backend cpu --sizes 1,8,64 --output cpu.json
~~~

## Run, replay, compare

~~~sh
python hbm.py list
python hbm.py run --device 0 --sizes 4,64,256 --tests read,write,copy,triad,stride32,gather,chase --repeats 8 --output baseline-a.json
python hbm.py run --device 0 --sizes 4,64,256 --tests read,write,copy,triad,stride32,gather,chase --repeats 8 --output candidate-a.json
python hbm.py verify baseline-a.json
python hbm.py compare baseline-a.json candidate-a.json
python hbm.py run --device 0 --sizes 1,16,128 --tests h2d,d2h,d2d --output transfers.json
~~~

Output filenames must be new. With no output path the runner prints the table. Set `--engine PATH` for a nondefault build location. The default suite tests seven workload types at 4, 64 and 256 MiB with five measured repetitions per cell. Use `--sizes` to sweep below and above the cache capacity of interest. Each cell runs in its own process. The general bandwidth runner allocates four device arrays plus host setup, validation and result buffers; allow up to six times the requested array size in host memory. Start small if memory is limited.

| Workload | Operation and timed units |
|---|---|
| read | Sequential 32-bit input with per-worker modular sums. Count 4 input bytes per element; checksum writes excluded from byte accounting. |
| write | Store each index as a 32-bit value. Count 4 bytes per element. |
| copy | Sequential array copy. Count 8 bytes per element, read plus write. |
| triad | Unsigned 32-bit A + 3 × B modulo 2³². Count 12 bytes per element. |
| stride32 | Read every 32nd word, then the next residue class; visit each word once and write sequentially. Count 8 bytes per element. |
| gather | Read one permutation index and one indexed input word, then write one output word. Count 12 logical bytes per element. |
| chase | Follow one dependent chain in a seeded randomized cycle of 4-byte nodes. Each repeat advances its start and follows up to 262,143 links. Report ns/load including loop and amortized kernel overhead. |
| h2d / d2h / d2d | CUDA asynchronous copies, page-locked host endpoints for host transfers. Count the payload once per transfer. The D2D metric therefore uses a different byte convention from the copy kernel. |

GPU streaming uses 256 threads/block and up to four blocks per SM. The chase uses one thread. CPU tests use one optimized native thread. Timers cover the kernel or transfer via CUDA events, or the host loop via a monotonic clock. Allocation, poisoning, host transfers for validation and comparisons are outside timing. Each warm-up and measured result is checked, including all destination words for writes, copies, gathers and triads, per-worker sums for reads and the independently determined endpoint for chase.

Reports preserve raw durations, byte or load counts, validation flags, backend, device, engine hash and configuration. Verification checks completeness and accounting, and recomputes median and observed ranges excluding warm-up. Comparison requires matching workloads, sizes, backend and repeat count; ratios above one always mean faster. For publishable comparisons also match source/compiler options, host placement, competing workloads and clock policy. JSON replay checks the recorded measurements and cannot independently prove physical traffic. Logical bandwidth includes cache hits. The host engine measures single-thread performance and has no NUMA or CPU-affinity pinning.

## Relationship to the research protocols

This is a general-purpose measurement path. Its integer, scalar copy and triad use a different workload from the frozen FP32 vector H200 pilot. Use the original protocols to reproduce published HBM ceiling comparisons, NVML telemetry, dense KV gather or fine-grained locality studies. [Frozen pilot](../README.md#frozen-pilot-protocol) · [KV gather](../kv_gather/PROTOCOL.md) · [Pointer chase](pointer-chase.md)

## Replay the full H200 suite

From the repository root, verify the 30 conditions and regenerate the figures with:

~~~sh
python hbm.py verify results/suite-h200/report.json
python suite/plot_h200.py
~~~

The verifier uses the Python standard library. The figure script additionally requires Matplotlib. It checks the report SHA-256 and recorded engine hash against the acquisition inventory, excludes repeat zero and plots median and min–max over five measured samples per cell. Each kernel rate divides accounted bytes by duration in ns; the latency test divides duration by the number of dependent loads. Transfer rates count payload once. The script also prints the median table.

To acquire the same test matrix after building the suite, run `python hbm.py run --backend cuda --sizes 4,64,256 --repeats 5 --tests read,write,copy,triad,stride32,gather,chase,h2d,d2h,d2d --output h200-run.json`. [Technical blog and all three figures](blog/h200-suite.md) · [Verified JSON](../results/suite-h200/report.json) · [Acquisition details](../results/suite-h200/)

## Compare the B300 SXM6 AC and H200

Both archived runs cover six bandwidth kernels, a dependent pointer chase and three transfers at 4, 64 and 256 MiB per array. At 64 MiB the B300 chase median was 31% lower. At 256 MiB the largest transfer difference was device-to-device, with the B300 moving 47% more payload per second. [Technical blog and figures](blog/b300-h200-suite.md) · [All medians](../results/suite-b300/README.md) · [H200 JSON](../results/suite-h200/report.json) · [B300 JSON](../results/suite-b300/report.json)

Replay from the repository root. The figure script requires Matplotlib and checks both acquisition hashes before plotting medians and observed repeat ranges.

~~~sh
python hbm.py verify results/suite-h200/report.json
python hbm.py verify results/suite-b300/report.json
python hbm.py compare results/suite-h200/report.json results/suite-b300/report.json
python suite/plot_b300_h200.py
~~~

## Replay the H200 KV swap

A 32K FP16 prefix occupied 4 GiB. With a 250 ms tool wait, median tool-ready-to-token latency was 8.636 ms resident, 87.398 ms on demand and 8.633 ms with prefetch. The restore rate was 54.447 GB/s on demand and 54.530 GB/s with prefetch. Resident trials kept the cache on the GPU throughout. [Verified JSON](../results/kv-swap-h200/report.json) · [Protocol](../kv_swap/README.md) · [Technical blog and figure](blog/h200-kv-swap.md)

From the repository root, replay the trial checks with Python. The second command requires Matplotlib and validates both acquisition hashes before rebuilding the figure.

~~~sh
python kv_swap/bench.py verify results/kv-swap-h200/report.json
python kv_swap/plot.py
~~~

## Replay the H200 tool-wait sweep

The sweep covers eight nominal waits from 0 to 125 ms. Read host timestamps for resumed TTFT and CUDA event durations for pinned restore bandwidth. At 75 ms the median prefetch penalty was 2.818 ms; by 79 ms prefetch and resident medians coincided to three decimal places. The resident control keeps its KV in device memory throughout. [Graphs and interpretation](blog/h200-kv-swap.md#how-much-tool-wait-hides-the-copy) · [Paired medians and all eight verified reports](../results/kv-wait-h200/README.md)

Run from the repository root. The verifier replays trial ordering, timestamps, token IDs and recorded cache checks. The Matplotlib script checks the acquisition hashes and plots each trial and its condition median.

~~~sh
python kv_swap/wait_sweep.py verify results/kv-wait-h200
python kv_swap/plot_wait_sweep.py
~~~

## Replay the H200 agentic cache traces

Compare four and twelve sessions across six retained GPU/host KV budgets. At 2/16 MiB, the twelve-session trace achieved 36/48 full-prefix hits, of which 4/48 were fully GPU-ready. It recomputed 15,104 prior tokens and recorded a median resumed TTFT of 0.788 ms. Each raw row records the prior block count, GPU blocks, host blocks, recomputed blocks, token and elapsed nanoseconds. Each block represents 256 prior tokens. [Verified JSON](../results/agent-cache-h200/report.json) · [Technical blog and graphs](blog/h200-agent-cache.md)

From the repository root, verify the hashes and independently replay the retention policy with Python. The second command uses Matplotlib to rebuild the capacity graphs.

~~~sh
python agent_cache/verify.py results/agent-cache-h200
python agent_cache/plot.py
~~~

## Replay partial-prefix results

For each returning turn, add the GPU and host blocks available before the first missing block. Multiply by 256 for prior tokens saved. Classify zero saved as a miss, the entire prior prefix as a full hit, and intermediate values as partial hits. Use the number of observations at the exact prefix length as the partial-hit rate denominator. The analysis verifies both archives and matches turns across GPUs by trace, capacity, session and turn. It counts shared policy outcomes once and keeps TTFT samples separate for each GPU. [H200 JSON](../results/agent-cache-h200/report.json) · [B300 JSON](../results/agent-cache-b300/report.json)

From the repository root, run the following with Python and Matplotlib.

~~~sh
python agent_cache/partial_prefix.py
~~~

The replay rebuilds three CSV tables and the six-panel comparison. The twelve-session trace contains 16 partial hits across 288 observations, with median partial-hit TTFT of 2.593 ms on H200 and 1.849 ms on B300. [Graph and CSV tables](../results/agent-cache-partial/) · [Technical blog](blog/h200-agent-cache.md#partial-prefix-reuse-on-h200-and-b300-sxm6-ac)

## Replay shared and private prefixes on H200

At each starting length the twelve-session replay records 12 initial requests and 48 returns per arm. Use the return rows for resumed TTFT. The verifier reconstructs both retention tiers, tracks the most recent session for each reusable block, checks the matching schedules and fresh suffixes, and validates greedy tokens against full recomputation. At 4K, shared returns averaged 4,379 saved prior tokens, including 3,157 from blocks last touched by another session. [Verified JSON](../results/shared-prefix-h200/report.json) · [Full hit counts and timings](../results/shared-prefix-h200/README.md)

From the repository root, run the verifier for the numerical table or the Matplotlib script to verify first and rebuild the six-panel figure.

~~~sh
python agent_cache/verify_shared.py
python agent_cache/plot_shared.py
~~~

[Technical blog and graphs](blog/h200-agent-cache.md#when-twelve-agents-share-the-same-starting-prefix)

## Compare shared prefixes across H200 and B300

The paired figure covers 512, 1,024, 2,048 and 4,096 starting tokens. It counts full-prefix hits over 48 returning turns per cell and averages saved tokens over those same turns, including misses. At 4K, both devices saved an average of 4,379 tokens with sharing versus 1,312 in the private arm. The verifier checks each device against its own reference tokens. The plotting script then compares cache accounting for every matched request before graphing the two latency series. [Technical blog and figure](blog/h200-agent-cache.md#shared-prefixes-on-b300-sxm6-ac-and-h200) · [Verified H200 JSON](../results/shared-prefix-h200/report.json) · [Verified B300 JSON](../results/shared-prefix-b300/report.json)

Rebuild the figure from the repository root with Python and Matplotlib.

~~~sh
python agent_cache/plot_shared_compare.py
~~~

## Replay the six-budget H200 prefix sweep

Run the command below from the repository root with Python and Matplotlib. It verifies the source and report hashes for each budget, reconstructs the two cache tiers and cross-session provenance, and checks all 2,880 recorded requests against the trace and reference tokens. The figures use the 2,304 returning requests, excluding initial requests. Each private/shared panel pair uses the same scale. [Technical blog and figures](blog/h200-agent-cache.md#how-the-kv-budget-changes-the-benefit-of-sharing-on-h200)

~~~sh
python agent_cache/plot_shared_budget.py
~~~

Verified JSON by retained GPU / pinned host budget in MiB: [0 / 0](../results/shared-budget-h200/blocks-0-0/report.json) · [2 / 0](../results/shared-budget-h200/blocks-8-0/report.json) · [2 / 4](../results/shared-budget-h200/blocks-8-16/report.json) · [2 / 16](../results/shared-budget-h200/blocks-8-64/report.json) · [8 / 4](../results/shared-budget-h200/blocks-32-16/report.json) · [32 / 32](../results/shared-budget-h200/blocks-128-128/report.json).

## Compare the six-budget sweeps

Each budget report contains 480 requests. The paired verifier checks the acquisition manifests and replays each placement against its recorded reference tokens. It then matches the per-turn cache decisions across GPUs. The comparison plots use 48 returning turns per prefix length and layout. Hit percentages and mean saved tokens coincide across devices. The latency figure keeps each device separate on a common millisecond scale. [Technical blog and graphs](blog/h200-agent-cache.md#six-cache-budgets-on-b300-sxm6-ac-and-h200)

| Retained GPU / host KV (MiB) | H200 verified JSON | B300 SXM6 AC verified JSON |
|---|---|---|
| 0 / 0 | [H200](../results/shared-budget-h200/blocks-0-0/report.json) | [B300](../results/shared-budget-b300/blocks-0-0/report.json) |
| 2 / 0 | [H200](../results/shared-budget-h200/blocks-8-0/report.json) | [B300](../results/shared-budget-b300/blocks-8-0/report.json) |
| 2 / 4 | [H200](../results/shared-budget-h200/blocks-8-16/report.json) | [B300](../results/shared-budget-b300/blocks-8-16/report.json) |
| 2 / 16 | [H200](../results/shared-budget-h200/blocks-8-64/report.json) | [B300](../results/shared-budget-b300/blocks-8-64/report.json) |
| 8 / 4 | [H200](../results/shared-budget-h200/blocks-32-16/report.json) | [B300](../results/shared-budget-b300/blocks-32-16/report.json) |
| 32 / 32 | [H200](../results/shared-budget-h200/blocks-128-128/report.json) | [B300](../results/shared-budget-b300/blocks-128-128/report.json) |

From the repository root, reproduce the common hit-rate and token-savings figures and the paired TTFT figure with Python, NumPy and Matplotlib.

~~~sh
python agent_cache/plot_shared_budget.py
python agent_cache/plot_paired_budgets.py
~~~

## Replay resumed TTFT percentiles

Each GPU contributes 2,304 returning-turn observations across six budgets, four prefix lengths and two layouts. Within each cell, the all-return series has 48 observations. Full, partial and miss partition those same turns. A full hit includes blocks restored from host memory. TTFT ends when the greedy token reaches the host.

Regenerate the CSV first to verify both sets of acquisition hashes and replay all cache decisions. Then build the figures with Matplotlib. Nearest-rank p50 can differ from the midpoint median in the earlier sweep tables. [Verified CSV with counts and all percentiles](../results/shared-budget-tails/resumed-ttft.csv) · [Technical blog](blog/h200-agent-cache.md#which-returns-set-the-latency-tail-on-h200-and-b300)

~~~sh
python agent_cache/shared_budget_tails.py
python agent_cache/plot_budget_tails.py
~~~

**Figures by GPU / pinned host KV budget (MiB)**

[0 / 0](../results/shared-budget-tails/tails-0-0.png) · [2 / 0](../results/shared-budget-tails/tails-2-0.png) · [2 / 4](../results/shared-budget-tails/tails-2-4.png) · [2 / 16](../results/shared-budget-tails/tails-2-16.png) · [8 / 4](../results/shared-budget-tails/tails-8-4.png) · [32 / 32](../results/shared-budget-tails/tails-32-32.png)

## Replay the long H200 tail trial

The 4K trial retains 2 MiB of GPU KV and 4 MiB of pinned host KV. Its two arms each contain 256 initial requests and 1,024 returns. Only returns enter the quantiles. Group each return by the number of prior blocks recovered across both tiers: all, some or none. Sort the host-measured TTFT values within each group and take the one-based rank ceiling(n × percentile / 100). A class with zero observations has no percentile.

Run the verifier to check acquisition hashes, reconstruct both cache tiers and reproduce the counts, quantiles and paired session-bootstrap interval. The plot command runs the verifier first and needs Matplotlib. [Verified JSON](../results/long-tail-h200/report.json) · [Technical blog and graph](blog/h200-agent-cache.md#a-longer-h200-trial-at-4k)

~~~sh
python agent_cache/verify_long_tail.py
python agent_cache/plot_long_tail.py
~~~

## Compare long 4K tails on B300 and H200

Replay both archives from the repository root. The first command uses Python alone and prints return counts, distinct session counts and nearest-rank p50/p95/p99 by hit class. The second also generates the paired figure and requires Matplotlib.

~~~sh
python agent_cache/compare_long_tail.py
python agent_cache/compare_long_tail.py --plot
~~~

The verifier checks each acquisition manifest, reconstructs the matched trace and retained blocks, and checks greedy tokens against each device’s own uncached reference. Only turns after each initial request enter TTFT percentiles. A full hit can require restoring KV from pinned RAM; a partial hit reuses the contiguous retained prefix and recomputes its missing suffix. Empty classes have no percentile. [Technical blog and graph](blog/h200-agent-cache.md#long-4k-tail-replication-on-b300-sxm6-ac-and-h200) · [Verified B300 JSON](../results/long-tail-b300/report.json) · [Verified H200 JSON](../results/long-tail-h200/report.json)
