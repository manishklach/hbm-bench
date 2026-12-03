"""Replay the frozen bundle and draw the H200 KV gather comparison."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from verify import verify

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--compare", action="store_true", help="include the Montreal replication")
parser.add_argument("--b300", action="store_true", help="compare B300 with both H200 runs")
args = parser.parse_args()
compare = args.compare or args.b300
trials = ["kv-gather", "kv-gather-replica"] if compare else ["kv-gather"]
if args.b300:
    trials.append("kv-gather-b300")
fig, axes = plt.subplots(len(trials), 2, figsize=(10, 4.4*len(trials)), sharey=True,
                         squeeze=False, layout="constrained")
for index, name in enumerate(trials):
    trial = root / "results" / name
    rows = verify(trial / "evidence")
    if rows != json.loads((trial / "summary.json").read_bytes()):
        raise ValueError(f"Replayed summaries differ for {name}")
    for ax, batch in zip(axes[index], (32, 128)):
        for fmt, color, shape, offset in [("fp16", "#18546c", "o", -.10), ("int4", "#aa501c", "s", .10)]:
            cells = sorted((r for r in rows if r["batch"] == batch and r["format"] == fmt),
                           key=lambda r: (r["block_tokens"], r["layout"]))
            y = [r["median_ns_per_token"] for r in cells]
            errors = [[m-r["range_ns_per_token"][0] for m,r in zip(y,cells)],
                      [r["range_ns_per_token"][1]-m for m,r in zip(y,cells)]]
            ax.errorbar([i+offset for i in range(4)], y, yerr=errors, fmt=shape, capsize=4,
                        color=color, label=fmt.upper())
        ax.set(title=f"Batch {batch}", xticks=range(4), xlim=(-.45,3.45),
               xticklabels=["8\ncontiguous","8\nscattered","4,096\ncontiguous","4,096\nscattered"],
               xlabel="Tokens per block / physical layout")
        ax.grid(axis="y", alpha=.2)
        if compare:
            gpu = "B300 SXM6 AC" if name == "kv-gather-b300" else f"H200 {index+1}"
            ax.set_title(f"{gpu}  /  Batch {batch}")
    axes[index, 0].set_ylabel("Gather time per KV row (ns/token)")
axes[0, 1].legend()
title = "B300 and H200" if args.b300 else "H200"
fig.suptitle(f"{title} KV gather  |  median and range of eight launches")
filename = "h200-kv-gather-replication.png" if compare else "h200-kv-gather.png"
if args.b300:
    filename = "b300-h200-kv-gather.png"
fig.savefig(root / "docs/blog" / filename, dpi=180)
