# Replay the H200 dependent-load latency sweep

Run these commands from the repository root. Verification requires Python 3. Rendering also requires Matplotlib.

~~~sh
python pointer_chase/verify.py
python pointer_chase/plot.py
~~~

The verifier checks the SHA-256 inventory, device identity, 60 MiB L2 field, 32-byte nodes, all 66 expected size/repeat pairs, load counts, final indices and successful sensor reads. For each measured traversal compute `1,000,000 × event_ms / loads`, discard repeat 0 (warm-up), then take the median and range within the working-set size. Sensor ranges include the readings before and after repeats 1–5. The plotter reruns verification and writes the figure to `docs/blog/h200-pointer-chase.png`.

To collect a new sweep on an H200 with CUDA and NVML available, run `bash pointer_chase/run.sh` from the repository root in a checkout without an existing evidence directory. The archived experiment used ascending sizes and one seeded cycle per size. Its repeat ranges describe variation within that cycle and allocation. [Technical blog and figure](blog/h200-pointer-chase.md) · [Verified evidence](../results/pointer-chase/evidence/) · [Results table](../results/pointer-chase/)
