"""Plot verified agent-cache trace measurements."""
from pathlib import Path
import matplotlib.pyplot as plt
from verify import verify

folder = Path(__file__).resolve().parents[1] / "results/agent-cache-h200"
rows = verify(folder)
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout="constrained")
for sessions, color in [(4, "#096b71"), (12, "#994619")]:
    group = [row for row in rows if row[0] == sessions]
    for ax, values in zip(axes, ([100*r[3]/r[5] for r in group],
                                 [r[7] for r in group], [r[8] for r in group])):
        ax.plot(range(len(group)), values, "o-", color=color, label=f"{sessions} sessions")
        ax.grid(axis="y", alpha=.2)
axes[0].legend()
axes[0].set_ylabel("Full-prefix hits (%)")
axes[1].set_ylabel("Recomputed prior tokens")
axes[2].set_ylabel("Median TTFT (ms)")
axes[2].set_xticks(range(len(group)), [f"{r[1]/4:g} / {r[2]/4:g}" for r in group])
axes[2].set_xlabel("Retained KV capacity, GPU / pinned host (MiB)")
fig.savefig(folder / "capacity.png", dpi=160)
