# Replay the matched COPY comparison

From the repository root, use Python 3 to replay the archived experiment. Matplotlib is required only for the graph.

~~~sh
python copy_control/verify.py results/copy-control/evidence
python copy_control/plot.py results/copy-control/evidence results/copy-control/throughput.png
~~~

The verifier checks the on-pod SHA-256 inventory, shared-library linkage, repeat sequence, array size and copy count. It re-derives effective decimal GB/s from elapsed milliseconds as `2 × 2^30 × copies / (milliseconds × 10^6)`. For bandwidthTest it checks the post-timing read-back record, sample PASS and agreement with the sample's printed bandwidth to rounding precision. Compare the replay output with the [published packet](../results/copy-control/packet.json).

| Comparison at 1, 32 or 100 copies | What to hold fixed | What it tests |
|---|---|---|
| HBM Bench versus BabelStream driver | Shared kernel or D2D API, array size, copy count | Effect of timing and dispatch harness |
| Scalar versus vector | Driver, array size, copy count | Combined kernel and launch-geometry effect |
| D2D versus bandwidthTest | D2D API, payload accounting, copy count | Agreement with the NVIDIA sample |

For example, at 32 copies the vector-kernel medians were 3,828.2 and 3,835.5 GB/s across drivers. At 100 copies, the event-timed D2D API and bandwidthTest measured 4,244.7 and 4,244.8 GB/s. For a new acquisition, use the pinned revisions and fresh-directory procedure in the [experiment record](../results/copy-control/README.md). [Technical blog](blog/one-h200-two-timers.md) · [Verified raw inputs](../results/copy-control/evidence/)
