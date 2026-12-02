"""Render the verified four-order H200 locality sweep."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here.parent
subprocess.run([sys.executable, str(here / "verify.py"), "--region-sweep"], check=True)
path = root / "results/region-sweep/evidence/windows.ndjson"
device, *rows = map(json.loads, path.read_bytes().splitlines())
sizes = sorted({r["mib"] for r in rows})
fig, (latency, gap) = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
for pattern, label, style, color, marker_size in [
    ("random", "Fully random", "o-", "#26374a", 5),
    ("4KiB", "4 KiB", "o-", "#00796b", 9),
    ("64KiB", "64 KiB", "s--", "#ba541c", 6),
    ("2MiB", "2 MiB", "^:", "#634395", 4),
]:
    medians = [median(1e6*r["ms"]/r["loads"] for r in rows
                      if r["rep"] and r["pattern"] == pattern and r["mib"] == size)
               for size in sizes]
    style_args = dict(label=label, color=color, markersize=marker_size, markerfacecolor="none")
    latency.plot(sizes, medians, style, **style_args)
    if pattern == "random":
        control = medians
    else:
        gap.plot(sizes, [a-b for a,b in zip(control, medians)], style, **style_args)
boundary = device["l2_bytes"] / 2**20
for axis in (latency, gap):
    axis.axvline(boundary, linestyle="--", linewidth=1, color="#666666")
    axis.grid(axis="y", alpha=.2)
latency.text(boundary+2, 316, f"{boundary:g} MiB L2", color="#555555")
latency.set(ylabel="Median latency (ns/load)", title="Dependent loads on H200 by locality region size")
latency.legend(loc="lower right", ncol=2)
gap.set(ylabel="Random minus local (ns/load)", xlabel="Node-array footprint (MiB)",
        xticks=[4,16,32,48,60,72,96,128,160,192])
fig.savefig(root / "docs/blog/h200-locality-regions.png", dpi=180)
