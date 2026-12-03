# Replaying the H200 KV-gather comparison

From the repository root, run the verifier with Python 3. Rendering also requires Matplotlib.

~~~sh
python kv_gather/verify.py results/kv-gather/evidence
python kv_gather/plot.py
~~~

Verification checks the SHA-256 inventory, cell and repeat order, recorded correctness flags, row counts and finite positive event times. The plotter compares all 16 replayed summaries with the archived JSON and writes the figure to `docs/blog/h200-kv-gather.png`. The GPU runner checked every output element against the CPU oracle at acquisition time.

For each timed launch, compute `event_ms × 1,000,000 / (batch × 512)`. Exclude repeat zero and take the median and observed range across repeats 1–8. For format speedup divide the FP16 median by the INT4 median at identical batch, block size and layout. For scattering cost divide the scattered median by the contiguous median at fixed format, batch and block size, subtract one and multiply by 100. A logical block size of 8 or 4,096 refers to tokens for both formats; the corresponding FP16 payloads occupy 4 KiB or 2 MiB.

[Technical blog and graph](blog/h200-kv-gather.md) · [Matched comparisons](../results/kv-gather/) · [Verified raw bundle](../results/kv-gather/evidence/) · [Frozen protocol](../kv_gather/PROTOCOL.md)

## Two-GPU comparison

Run the following from the repository root. The plotting command verifies both raw inventories, recomputes all 32 cell summaries and compares them with the archived JSON before writing `docs/blog/h200-kv-gather-replication.png`.

~~~sh
python kv_gather/verify.py results/kv-gather-replica/evidence
python kv_gather/plot.py --compare
~~~

Read across columns to compare batches and down rows to compare GPUs. Compute each FP16/INT4 ratio within one batch, layout, block size and allocation. The eight-repeat ranges describe within-condition variation. [Blog and graph](blog/h200-kv-gather.md#what-replicated-on-a-second-h200) · [First verified bundle](../results/kv-gather/evidence/) · [Second verified bundle](../results/kv-gather-replica/evidence/)

## Three-GPU comparison

Run `python kv_gather/plot.py --b300` from the repository root with Matplotlib installed. This replays the three raw inventories, checks all 48 recomputed summaries against the published JSON and writes `docs/blog/b300-h200-kv-gather.png`. The B300 bundle records the native sm_103 build target. For a text-only replay of its timing and byte accounting use `python kv_gather/verify.py results/kv-gather-b300/evidence`.

Read across a row to compare batches and down a column to compare GPUs. Each point is ns per gathered row, derived from CUDA-event elapsed time divided by all rows in the launch. Compute format speedup within the same GPU, batch, layout and block size. [Blog and figure](blog/h200-kv-gather.md#does-the-batch-128-advantage-carry-over-to-b300) · [H200 #1 bundle](../results/kv-gather/evidence/) · [H200 #2 bundle](../results/kv-gather-replica/evidence/) · [B300 bundle](../results/kv-gather-b300/evidence/)

## Four-GPU repeat audit

From the repository root run `python kv_gather/audit_repeats.py` with Matplotlib installed. The script checks all four inventories, acquisition order and correctness flags, and requires all 64 recomputed cell summaries to match the published JSON. It then plots 512 measured launches in their original order. Both plots omit the 64 warm-ups. Kernel time per row is CUDA-event milliseconds multiplied by one million and divided by gathered rows. The script prints matched-position counts, range overlap, sensitivity to dropping repeat 1 or the slowest launch, and within-cell drift. Drift is 100 times the last-four median divided by the first-four median, minus 100. Microsecond gaps compare the two B300 cell medians using either eight launches or the final four.

[Figures and interpretation](blog/h200-kv-gather.md#four-gpu-timing-audit) · [H200 #1](../results/kv-gather/evidence/) · [H200 #2](../results/kv-gather-replica/evidence/) · [B300 #1](../results/kv-gather-b300/evidence/) · [B300 #2](../results/kv-gather-b300-replica/evidence/)

## Balanced B300 diagnostic

From the repository root run `python kv_gather/verify_diagnostic.py` to replay the archived schedule, event timings, recorded correctness checks, sensor timestamps and SHA-256 inventory. Run `python kv_gather/plot_diagnostic.py` with Matplotlib installed to reproduce the figure. It verifies the bundle first and plots 32 medians with observed eight-window ranges.

Gather time is event milliseconds × 1,000,000 divided by launches × rows per launch (batch × 512). For COPY, count 256 MiB read plus 256 MiB written per transfer; its grouped window uses 32 transfers. The verifier excludes warm-ups from medians and sensor ranges. Gather correctness was checked against the full CPU oracle after each window, including the final output of a group. [Technical blog and graph](blog/h200-kv-gather.md#balanced-b300-diagnostic) · [Verified bundle](../results/kv-diagnostic/evidence/)
