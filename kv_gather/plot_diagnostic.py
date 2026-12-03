"""Rebuild the balanced B300 diagnostic figure from verified event windows."""
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here.parent
subprocess.run([sys.executable, str(here / "verify_diagnostic.py")], check=True)
samples = defaultdict(list)
path = root / "results/kv-diagnostic/evidence/windows.ndjson"
for r in map(json.loads, path.read_bytes().splitlines()):
    if r["op"] == "gather" and r["rep"]:
        key = (r["batch"], r["n"], r["block"], r["scatter"], r["format"])
        samples[key].append(r["ms"] * 1e6 / (r["n"] * r["batch"] * 512))

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, layout="constrained")
for ax, (batch, n) in zip(axes.flat, product((32, 128), (1, 256))):
    for fmt, offset, marker, color in [("fp16", -.1, "o", "#225670"), ("int4", .1, "s", "#ad501c")]:
        groups = [samples[batch, n, block, scatter, fmt]
                  for block, scatter in product((8, 4096), (0, 1))]
        centers = [median(group) for group in groups]
        errors = [[m-min(g) for m,g in zip(centers,groups)], [max(g)-m for m,g in zip(centers,groups)]]
        ax.errorbar([i+offset for i in range(4)], centers, yerr=errors, fmt=marker,
                    color=color, capsize=3, label=fmt.upper())
    ax.set(title=f"Batch {batch}  /  {n} launch{'es' if n != 1 else ''} per window",
           xticks=range(4), xticklabels=["8\ncontiguous","8\nscattered","4,096\ncontiguous","4,096\nscattered"],
           xlim=(-.5,3.5))
    ax.grid(axis="y", alpha=.2)
axes[0,1].legend()
fig.supylabel("Gather time per KV row (ns/token)")
fig.supxlabel("Tokens per block / physical layout")
fig.suptitle("B300 SXM6 AC  |  median and range of eight measured windows")
fig.savefig(root / "docs/blog/b300-kv-diagnostic.png", dpi=180)
