"""Plot the two traversal orders measured on the same H200."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here.parent
subprocess.run([sys.executable, str(here / "verify.py"), "--page-local"], check=True)
source = root / "results/page-local/evidence/windows.ndjson"
device, *rows = map(json.loads, source.read_bytes().splitlines())
sizes = sorted({r["mib"] for r in rows})
fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
for pattern, label, style, color in [
    ("random", "Fully random", "o-", "#12566c"),
    ("page-local", "Random within 4 KiB regions", "s--", "#ab4c1d"),
]:
    groups = [[1e6*r["ms"]/r["loads"] for r in rows
               if r["rep"] > 0 and r["pattern"] == pattern and r["mib"] == size]
              for size in sizes]
    centers = [median(group) for group in groups]
    errors = [[m-min(g) for m,g in zip(centers,groups)], [max(g)-m for m,g in zip(centers,groups)]]
    ax.errorbar(sizes, centers, yerr=errors, fmt=style, color=color, label=label,
                markerfacecolor="none", capsize=3)
l2 = device["l2_bytes"] / 2**20
ax.axvline(l2, color="#555555", linestyle=":", label=f"Reported L2 capacity ({l2:g} MiB)")
ax.set(xlabel="Node-array footprint (MiB)", ylabel="Median dependent-load latency (ns/load)",
       title="H200 latency by working-set size and traversal order",
       xticks=[4,16,32,48,60,72,96,128,160,192])
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=.2)
fig.savefig(root / "docs/blog/h200-page-local.png", dpi=180)

