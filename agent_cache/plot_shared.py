"""Plot returning-turn metrics from the verified H200 shared-prefix trace."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import matplotlib.pyplot as plt
from shared_prefix import BLOCK, LENGTHS, events_for

here = Path(__file__).resolve().parent
folder = here.parent / "results/shared-prefix-h200"
subprocess.run([sys.executable, str(here / "verify_shared.py")], check=True)
runs = json.loads((folder / "report.json").read_text())["runs"]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
panels = list(axes.flat)
for shared, label, color, offset in [(False, "Private", "#455985", -.19),
                                       (True, "Shared", "#08796e", .19)]:
    for i, length in enumerate(LENGTHS):
        run, = [r for r in runs if (r["shared"], r["length"]) == (shared, length)]
        last = {}
        returns = []
        for event, row in zip(events_for(length, shared), run["rows"], strict=True):
            _, sid, turn, _, keys, prior = event
            used = row["gpu_blocks"] + row["host_blocks"]
            other = sum(last[k] != sid for k in keys[:used])
            if turn > 1:
                returns.append((used, prior, other, row["ttft_ns"] / 1e6))
            last.update(dict.fromkeys(keys, sid))
        values = [100*mean(u==p for u,p,_,_ in returns), 100*mean(u>0 for u,_,_,_ in returns),
                  100*mean(o>0 for _,_,o,_ in returns), BLOCK*mean(u for u,_,_,_ in returns),
                  BLOCK*mean(o for _,_,o,_ in returns), median(t for *_,t in returns)]
        for ax, v in zip(panels, values):
            ax.bar(i+offset, v, width=.36, color=color, label=label if i==0 else None)
for i, (ax, title, unit) in enumerate(zip(panels,
        ["Full prior prefix", "Any prefix reuse", "Any cross-session reuse",
         "All prior tokens saved", "Tokens reused across sessions", "Resumed time to first token"],
        ["Returning turns (%)"]*3 + ["Mean tokens / return"]*2 + ["Median (ms)"])):
    ax.set(title=title, ylabel=unit, xticks=range(4), xticklabels=["512","1K","2K","4K"])
    if i < 3:
        ax.set_ylim(0,105)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
fig.legend(*panels[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
fig.supxlabel("Initial prefix length (tokens; 1K = 1,024)")
fig.savefig(folder / "returning-turns.png", dpi=180)
