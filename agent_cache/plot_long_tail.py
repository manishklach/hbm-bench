"""Verify the long H200 trial and plot nearest-rank return latency by hit class."""
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
folder = here.parent / "results/long-tail-h200"
subprocess.run([sys.executable, str(here / "verify_long_tail.py")], check=True)
runs = json.loads((folder / "report.json").read_bytes())["runs"]
fig, panels = plt.subplots(2, 2, sharey=True, figsize=(9, 6.4), layout="constrained")
for ax, kind in zip(panels.flat, ("all", "full", "partial", "miss")):
    counts = []
    for run in runs:
        shared = run["shared"]
        values = []
        for row in run["rows"]:
            if row["turn"] == 1:
                continue
            missing = row["recomputed_blocks"]
            category = "full" if missing == 0 else "miss" if missing == row["prior_blocks"] else "partial"
            if kind in ("all", category):
                values.append(row["ttft_ns"])
        n = len(values)
        label = "Shared" if shared else "Private"
        counts.append(f"{label} n={n:,}")
        if n:
            values.sort()
            ms = [values[(n*q+99)//100-1]/1e6 for q in (50, 95, 99)]
            offset = .18 if shared else -.18
            ax.bar([i+offset for i in range(3)], ms, width=.34, label=label,
                   color="#08796e" if shared else "#525687")
    ax.set_title(f"{kind.capitalize()} returns\n" + "   ·   ".join(counts), fontsize=11)
    ax.set_xticks(range(3), ["p50", "p95", "p99"])
    ax.set_ylabel("Resumed TTFT (ms)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
fig.savefig(folder / "hit-class-tails.png", dpi=180)
