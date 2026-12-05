# KV measurement protocol extension v0.1

**Status: proposed preregistration, zero acquisitions.** KV gather v1 remains the reference workload. Each experiment below can qualify independently. Freeze the completed run manifest in Git before collecting outcomes. A change to a workload, split, gate or estimator after that point requires a new protocol revision. Archive failed and unavailable cells alongside successful cells.

## Common evidence and reporting

Record source and executable hashes, device and placement, driver and framework, clocks, power limit, profiler configuration, run order, seeds and all raw observations. For model trials also pin model, tokenizer, prompts, attention backend, context lengths, precision, decoding settings and output limit. Preserve identical requests across paired arms. Use two independent allocations per GPU variant for replicated claims and report placements separately. Publish medians, sample counts, observed ranges and per-trial values. For tails use nearest-rank quantiles and identify the observational unit. Use paired resampling by independent session or prompt, keeping its turns and tokens together, for 95% intervals. Report per-placement estimates even when their directions disagree. An observed difference, a null result and an unavailable measurement are separate outcomes.

## 1. Physical DRAM traffic per gathered KV token

Keep all 16 [gather v1 cells](../kv_gather/PROTOCOL.md), identical inputs, eight measured launches per cell and the bitwise CPU oracle. Run original CUDA-event timings without a profiler. In a companion pass identify each target kernel by launch index and cell; exclude generation, poisoning, oracle reads and copies. Query the actual device for supported DRAM read-byte and write-byte counters and L2 sector hits and lookups. Archive counter names, units, aggregation, scope, replay passes and cache-control settings. Record whether profiling reproduces the original cache preparation. Keep cold/replayed and application-state results in separate series.

Report DRAM read and write bytes separately, their sum divided by the number of gathered KV rows, and L2 sector hit fraction from compatible summed hits and lookups. Retain v1 logical-byte totals in adjacent columns. Label hardware traffic as whole-kernel traffic including output stores. A missing counter, denied permission, ambiguous launch mapping or failed output check leaves the associated physical metric unavailable. Never substitute utilization or logical bandwidth. Profiling a whole fused INT4 kernel cannot apportion elapsed time between loads and unpacking. Use matched packed-copy and unpack/rescale controls with identical input layout and declared output bytes for an incremental-cost comparison; report any difference in traffic. A subtraction alone does not establish an instruction-level time breakdown.

## 2. Retained attention mass and resumed p99 by eviction budget

Run 10%, 25%, 50% and 75% of eligible KV blocks, with a full-cache reference. Freeze block size, rounding, minimum one block, mandatory sink/recent blocks and tie-breaking. Charge mandatory blocks to every arm. Compare LRU, H2O-style accumulated historical attention, attention heat and frozen WOW. Before running, provide a versioned implementation and exact update rule for each arm, including heat decay, recency reservation, update cadence and scoring overhead. If an arm lacks a definition, record it as pending.

At each decision, score only from evidence available before eviction. Use the unpruned FP16 reference on the identical teacher-forced continuation to compute the fraction of next-query attention probability on retained historical positions. Normalize over eligible history and record zero-denominator cases. Average within head and layer, then within return and session. Archive block selections so the mass can be recomputed. Measure wall-clock resumed TTFT on the actual pruned execution, including scoring and restoration, in a separate uninstrumented run. Report full/partial/miss counts, reused tokens, retained mass and latency at each budget. Require at least 1,000 returning turns from at least 100 independent sessions per arm/budget/placement for the p99 comparison. Smaller samples remain descriptive.

**Quality gate.** Pair the same real model inputs against full-cache FP16. Record attention-output max absolute error and cosine similarity, corpus negative log-likelihood and derived perplexity delta, and long-context retrieval accuracy by context length and needle position. Freeze task-specific noninferiority margins and sample sizes before outcomes. Until then report tradeoffs only. The exactly representable gather fixtures can pass with zero error even when model quality degrades on real activations.

## 3. Frozen predictor versus oracle

Use the same decisions and budgets as experiment 2. Define the oracle as the highest next-query reference-attention-mass blocks under the same mandatory-block constraint. For optional selections report precision = intersection / predicted count and recall = intersection / oracle count. For equal-sized top-k sets these are identical; report k and overlap counts. Skip empty optional sets with an explicit count. Also report retained mass, since adjacent ranks can carry near-identical mass.

Split by session or source document before training. Freeze predictor artifact hash, feature extraction, training/split manifest and checkpoint before opening holdout results. No future attention or held-out tuning may enter its features. Compare WOW with each baseline on paired held-out returns. Report frozen gain over LRU and the attainable oracle gain in percentage points. Report their ratio only when oracle gain is positive. If comparing gain before and after freezing, preregister a separately trained comparator evaluated on the same untouched holdout. An oracle-normalized ratio alone cannot answer that question.

## 4. Decode tails and SLO throughput

Use the same pinned model and request trace for dense FP16 and each candidate implementation. Freeze batch sizes 1, 8, 32 and 128, scheduler, concurrency, warm-up, prompt lengths, output lengths and numeric service-level objectives before acquisition. Distinguish application token delivery from synchronized batch decode-step timing. For each request exclude its first token from inter-token gaps. Report gap p50/p95/p99, per-request mean time per output token after the first (TPOT), TTFT, generated tokens/s and SLO goodput. Define goodput as output tokens from requests meeting both the frozen TTFT and inter-token objectives divided by elapsed wall time. Publish offered load and failed-request counts.

Require at least 1,000 measured gaps and 100 completed requests per cell and placement to label gap p99. Archive unprofiled measurements as primary. In a separate trace report kernel interval union, uncovered time and host launch API durations. Time between kernels can include dependencies or scheduling delays. Preserve a gather speedup with unchanged decode latency as an end-to-end null result.

## 5. Energy for gather, decode and restore

Record cumulative device-energy readings and synchronized phase boundaries for each workload; archive timestamped power samples as an integration cross-check. Warm up first and repeat inside measured windows until each window spans at least 20 observed counter increments. Reject resets, zero advance, incomplete work or ambiguous device ownership. If cumulative energy is unavailable, label any power-integrated estimate separately and publish sampling coverage. Report gross device energy, duration, mean watts and idle watts. Host and storage energy require separate meters.

Use joules per gathered KV row, per generated token, and per restored GiB as primary denominators. Also report restore joules per restored prefix token with its KV byte size. For cache hits, partial hits and misses, aggregate only windows attributable to that class and report total joules / completed turns alongside tokens reused and recomputed. Mixed windows can support whole-trace energy only. Pool joules and work before dividing. Report quality and latency alongside any efficiency claim.

## First executable milestone

Build a zero-spend importer and verifier for physical counters with fixtures for valid traffic, missing counters, denied access, profiler replay and a wrong launch mapping. On hardware, run a single capability probe and one matched FP16/INT4 pair before allocating time to all 16 cells. A successful pair establishes instrumentation readiness; the full physical-traffic claim requires coverage of all preregistered cells.

The existing [agent-cache report](../results/agent-cache-h200/report.json) already supports an offline companion analysis of partial-hit frequency, tokens saved per turn and TTFT by hit class and observed prefix length. Shared-prefix requests, NVMe restore, incorrect prefetches and allocator fragmentation each need new trace inputs or counters. Keep them as follow-on experiments.

[Offline counter importer, fixture tests and bundle format](../kv_gather/counters/README.md)
