"""Compare verified B300 and H200 return metrics by prefix length."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import matplotlib.pyplot as plt

from shared_prefix import BLOCK, LENGTHS

here = Path(__file__).resolve().parent
reports = {}
for gpu in ("h200", "b300"):
    subprocess.run([sys.executable, str(here / "verify_shared.py"), "--gpu", gpu], check=True)
    folder = here.parent / f"results/shared-prefix-{gpu}"
    data = json.loads((folder / "report.json").read_bytes())
    reports[gpu] = {(r["length"], r["shared"]): r["rows"] for r in data["runs"]}

fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for i, length in enumerate(LENGTHS):
    for shared, label, offset, color in [(False, "Private", -.19, "#475583"),
                                         (True, "Shared", .19, "#0a7769")]:
        h, b = [reports[g][length, shared] for g in ("h200", "b300")]
        fields = ("session", "turn", "prior_blocks", "gpu_blocks", "host_blocks", "recomputed_blocks")
        assert all(all(x[k] == y[k] for k in fields) for x, y in zip(h, b, strict=True))
        returns = [r for r in h if r["turn"] > 1]
        values = [100 * mean(r["recomputed_blocks"] == 0 for r in returns),
                  BLOCK * mean(r["gpu_blocks"] + r["host_blocks"] for r in returns)]
        values.extend(median(r["ttft_ns"] for r in rows if r["turn"] > 1) / 1e6 for rows in (h, b))
        for ax, value in zip(axes.flat, values):
            ax.bar(i + offset, value, width=.36, color=color, label=label if i == 0 else None)
for ax, title, unit in zip(axes.flat, ["Full-prefix hits · both GPUs", "Prior tokens saved · both GPUs",
                                       "H200 resumed TTFT", "B300 SXM6 AC resumed TTFT"],
                           ["Returning turns (%)", "Mean tokens per return", "Median (ms)", "Median (ms)"]):
    ax.set(title=title, ylabel=unit, xticks=range(4), xticklabels=["512", "1K", "2K", "4K"])
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
axes[0, 0].set_ylim(0, 100)
axes[1, 1].sharey(axes[1, 0])
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
fig.supxlabel("Initial prefix length (tokens; 1K = 1,024)")
fig.savefig(here.parent / "results/shared-prefix-b300/paired-returns.png", dpi=180)
