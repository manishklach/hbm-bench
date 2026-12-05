"""Verify six H200 archives and render the returning-turn capacity sweep."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from replay import BLOCK, CAPS
from shared_prefix import LENGTHS

here = Path(__file__).resolve().parent
folder = here.parent / "results/shared-budget-h200"
cells = {}
for gpu, host in CAPS:
    subprocess.run([sys.executable, str(here / "verify_shared.py"), "--sweep-budget",
                    str(gpu), str(host)], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((folder / f"blocks-{gpu}-{host}/report.json").read_bytes())
    for run in report["runs"]:
        rows = [r for r in run["rows"] if r["turn"] > 1]
        assert len(rows) == 48
        saved = [BLOCK * (r["gpu_blocks"] + r["host_blocks"]) for r in rows]
        cells[gpu, host, run["length"], run["shared"]] = dict(
            full=100*mean(r["recomputed_blocks"] == 0 for r in rows),
            any=100*mean(n > 0 for n in saved), tokens=mean(saved),
            ttft=median(r["ttft_ns"] for r in rows)/1e6)

for metric, title, fmt in [
        ("full", "Full-prefix hits (% of returns)", ".1f"),
        ("any", "Any prefix reuse (% of returns)", ".1f"),
        ("tokens", "Mean prior tokens saved per return", ",.0f"),
        ("ttft", "Median resumed time to first token (ms)", ".3f")]:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    vmax = 100 if metric in ("full", "any") else max(cell[metric] for cell in cells.values())
    for ax, shared in zip(axes, (False, True)):
        values = np.array([[cells[g,h,n,shared][metric] for n in LENGTHS] for g,h in CAPS])
        im = ax.imshow(values, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
        for (i,j), value in np.ndenumerate(values):
            ax.text(j, i, format(value, fmt), ha="center", va="center",
                    color="white" if value/vmax < .51 else "black", fontsize=9)
        ax.set(title="Shared" if shared else "Private", xlabel="Initial prefix (tokens)",
               xticks=range(4), xticklabels=["512","1,024","2,048","4,096"],
               yticks=range(len(CAPS)), yticklabels=[f"{g/4:g} / {h/4:g}" for g,h in CAPS])
    axes[0].set_ylabel("GPU / pinned host KV budget (MiB)")
    fig.suptitle(title)
    fig.savefig(folder / f"sweep-{metric}.png", dpi=180)
    plt.close(fig)
