"""Replay the frozen bundle and draw the H200 KV gather comparison."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from verify import verify

root = Path(__file__).resolve().parents[1]
trial = root / "results/kv-gather"
rows = verify(trial / "evidence")
if rows != json.loads((trial / "summary.json").read_bytes()):
    raise ValueError("Replayed timing summaries differ from the published packet")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, layout="constrained")
for ax, batch in zip(axes, (32, 128)):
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
axes[0].set_ylabel("Gather time per KV row (ns/token)")
axes[1].legend()
fig.suptitle("H200 KV gather  |  median and range of eight launches")
fig.savefig(root / "docs/blog/h200-kv-gather.png", dpi=180)
