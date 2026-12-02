# Replay the H200 dependent-load latency sweep

Run these commands from the repository root. Verification requires Python 3. Rendering also requires Matplotlib.

~~~sh
python pointer_chase/verify.py
python pointer_chase/plot.py
~~~

The verifier checks the SHA-256 inventory, device identity, 60 MiB L2 field, 32-byte nodes, all 66 expected size/repeat pairs, load counts, final indices and successful sensor reads. For each measured traversal compute `1,000,000 × event_ms / loads`, discard repeat 0 (warm-up), then take the median and range within the working-set size. Sensor ranges include the readings before and after repeats 1–5. The plotter reruns verification and writes the figure to `docs/blog/h200-pointer-chase.png`.

To collect a new sweep on an H200 with CUDA and NVML available, run `bash pointer_chase/run.sh` from the repository root in a checkout without an existing evidence directory. The archived experiment used ascending sizes and one seeded cycle per size. Its repeat ranges describe variation within that cycle and allocation. [Technical blog and figure](blog/h200-pointer-chase.md) · [Verified evidence](../results/pointer-chase/evidence/) · [Results table](../results/pointer-chase/)

## Paired locality sweep

Run the paired verifier and figure generator from the repository root.

~~~sh
python pointer_chase/verify.py --page-local
python pointer_chase/plot_page_local.py
~~~

The verifier checks both traversal endpoints and order for all 132 windows, the SHA-256 inventory, and the region-crossing counts for each complete cycle. It recomputes ns/load from CUDA-event milliseconds and load counts. The plotter renders the median and range of repeats 1–5 for each pattern and size, and reads the L2 marker from the device record. A new acquisition uses `bash pointer_chase/run.sh --page-local` in a clean checkout with no existing evidence directory. [Technical analysis and figure](blog/h200-pointer-chase.md#random-versus-page-local-traversal) · [Verified paired bundle](../results/page-local/evidence/)

## Four-order region sweep

From the repository root run `python pointer_chase/verify.py --region-sweep` to check all 264 archived traversals. Then run `python pointer_chase/plot_regions.py` with Matplotlib installed to rebuild the figure. The plotter replays verification before reading the CUDA-event windows. It divides each duration in nanoseconds by its load count, excludes repeat zero and computes a median per footprint and order. The lower panel subtracts each local median from the fully random median at the same size. Both panels mark the device-reported L2 capacity.

For a new H200 acquisition use `bash pointer_chase/run.sh --region-sweep` in a checkout with no existing evidence directory. The verifier checks the expected region sizes and full-cycle crossing counts, rotated order, traversal endpoints, bracketing sensor status and SHA-256 inventory. [Figure and interpretation](blog/h200-pointer-chase.md#how-large-does-a-locality-region-need-to-be) · [Verified bundle](../results/region-sweep/evidence/) · [Median and gap table](../results/region-sweep/)

## Fixed-footprint interleave sweep

From the repository root run `python pointer_chase/verify.py --interleave` to replay all 102 traversals. Run `python pointer_chase/plot_interleave.py` with Matplotlib installed to regenerate the figure. The plotter verifies the archive, excludes warm-up, converts CUDA-event milliseconds to ns/load and plots each median with its five-repeat range. Both horizontal baselines come from controls in this allocation. The fully random control is stored with K=0 and has no position on the log-scaled region-count axis.

The verifier checks the SHA-256 inventory, condition order, endpoint indices, sensor status, region crossings and region matches K positions apart. For a fresh acquisition, run `bash pointer_chase/run.sh --interleave` on an H200 from a checkout without an existing evidence directory. [Technical analysis and graph](blog/h200-pointer-chase.md#interleaving-regions-at-a-fixed-128-mib) · [Verified raw bundle](../results/interleave/evidence/)

## Fine interleave sweep

Run `python pointer_chase/verify.py --interleave-fine` from the repository root to replay all 143 archived traversals. Run `python pointer_chase/plot_interleave.py --fine` with Matplotlib to rebuild the fine-sweep figure. For each condition the script excludes warm-up, converts CUDA-event milliseconds to ns/load, then plots the median and observed minimum and maximum of twelve traversals. The control lines use the same allocation. Counts on the linear axis are the nominal widths of full groups. The final group contains the remainder after dividing 32,768 by that width.

The verifier checks the inventory, collection order, endpoint indices, region crossings, sensor readings and same-region matches at lag K, including matches in a partial group. A fresh H200 acquisition uses `bash pointer_chase/run.sh --interleave-fine` from a checkout with no existing evidence directory. [Blog and figure](blog/h200-pointer-chase.md#fine-interleave-results) · [Tail sizes and repeat ranges](../results/interleave-fine/) · [Verified bundle](../results/interleave-fine/evidence/)
