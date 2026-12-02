# Replaying the H200 COPY width and grid experiment

From the repository root, use Python 3 to derive all twelve summaries. The graph command additionally requires Matplotlib.

~~~sh
python copy_geometry/verify.py results/copy-geometry/evidence
python copy_geometry/plot.py
~~~

The verifier checks the inventory against SHA-256, both compiled access widths, launch geometry, execution order, repeat coverage and output-check flags. Compare its JSON output with the published packet. Each row gives repeat 1, then the median and range of repeats 2–8. For the width effect at a fixed grid and copy count, divide the float4 median by the scalar median and subtract one. At 32 copies the gains are 80.5% and 34.1% for the compact and larger grids respectively. For the geometry effect, hold width fixed and compare the two grids in the same direction.

The plots are written to `docs/blog/h200-copy-grids.png` and `docs/blog/h200-copy-width-gain.png`. A fresh hardware acquisition uses `bash copy_geometry/run.sh evidence` on a single H200 with CUDA. [Technical blog](blog/width-and-grid.md) · [Raw evidence](../results/copy-geometry/evidence/) · [Verified packet](../results/copy-geometry/packet.json)

## Replay the crossed block-count experiment

From the repository root run the following commands with Python 3 and Matplotlib.

~~~sh
python copy_geometry/verify.py results/copy-block-threads/evidence
python copy_geometry/plot_crossed.py
~~~

The second command compares every recomputed summary with the published JSON before writing the scalar and float4 plots. For a fresh acquisition on one H200 use `bash copy_geometry/run.sh evidence --cross-blocks` with a new output directory. The design rotates eight configurations within each repeat and runs each copy count separately. Compare medians within a panel while holding width and one launch dimension fixed. At 32 copies, raising threads per block improved scalar bandwidth by 41.1% at 528 blocks and reduced it by 32.0% at 262,144 blocks. [Comparison and graphs](blog/width-and-grid.md#when-increasing-threads-per-block-reverses-the-result) · [Source bundle](../results/copy-block-threads/evidence/) · [Summary JSON](../results/copy-block-threads/packet.json)
