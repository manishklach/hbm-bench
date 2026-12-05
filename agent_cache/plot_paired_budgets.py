"""Verify both shared-prefix sweeps and graph median resumed TTFT on one scale."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from replay import CAPS
from shared_prefix import LENGTHS

here = Path(__file__).resolve().parent
results = here.parent / "results"
subprocess.run([sys.executable, str(here / "compare_shared_budgets.py")], check=True)
cells = {}
for gpu in ("h200", "b300"):
    for g, h in CAPS:
        path = results / f"shared-budget-{gpu}/blocks-{g}-{h}/report.json"
        for run in json.loads(path.read_bytes())["runs"]:
            times = [r["ttft_ns"] for r in run["rows"] if r["turn"] > 1]
            assert len(times) == 48
            cells[gpu, g, h, run["length"], run["shared"]] = median(times) / 1e6

maximum = max(cells.values())
fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
for row, (gpu, label) in enumerate([("h200", "H200"), ("b300", "B300 SXM6 AC")]):
    for col, shared in enumerate((False, True)):
        ax = axes[row, col]
        values = np.array([[cells[gpu, g, h, n, shared] for n in LENGTHS] for g, h in CAPS])
        ax.imshow(values, vmin=0, vmax=maximum, cmap="viridis", aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                    color="white" if value < maximum * .51 else "black")
        ax.set(title=f"{label} · {'Shared' if shared else 'Private'}", xticks=range(4),
               xticklabels=["512", "1,024", "2,048", "4,096"], yticks=range(6),
               yticklabels=[f"{g/4:g} / {h/4:g}" for g,h in CAPS])
fig.suptitle("Median resumed TTFT (ms) · 48 returns per cell")
fig.supxlabel("Initial prefix length (tokens)")
fig.supylabel("GPU / pinned host KV budget (MiB)")
fig.savefig(results / "shared-budget-b300/paired-ttft.png", dpi=180)
