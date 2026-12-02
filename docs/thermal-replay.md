# Replay the H200 thermal study

From the repository root, use Python 3 to verify the raw archive and reconstruct the packet. The optional figure command also requires Matplotlib.

~~~sh
python thermal.py results/thermal/evidence
python verify.py results/thermal/evidence
python docs/blog/plot_hbm_temperature.py
~~~

The first command checks the inventory and known-answer outcomes, aligns sensor reads with monotonic repeat windows and emits the thermal packet. The second replays the bandwidth, repeatability and external-reference gates. The plot selects repeats 2–8 at 1 GiB per array, 2,048 launches and an observed fixed 3,201 MHz memory clock. Null sensor values retain their NVML status. A window without an interior poll contributes no temperature point.

Use the thermal acquisition directory for both commands. The older pilot under `results/evidence` has a different allocation and reference timings. [Thermal bundle](../results/thermal/evidence/) · [Expected packet](../results/thermal/packet.json) · [Technical blog and graphs](blog/h200-at-fixed-clock.md)
