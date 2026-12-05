"""Plot verified returning-turn outcomes for each trace and tier capacity."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from verify import verify

folder = Path(__file__).resolve().parents[1] / "results/agent-cache-h200"
rows = verify(folder)
fig, axes = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(11, 8),
                         layout="constrained")
for col, sessions in enumerate((4, 12)):
    group = [row for row in rows if row[0] == sessions]
    x = list(range(len(group)))
    hit, tokens, latency = axes[:, col]
    hit.set_title(f"{sessions} sessions · {group[0][5]} returning turns")
    for offset, field, color, label in [(-.19, 3, "#14766d", "Full prefix"),
                                        (.19, 4, "#454a89", "GPU-ready")]:
        hit.bar([i + offset for i in x], [100*r[field]/r[5] for r in group],
                width=.36, color=color, label=label)
    tokens.bar(x, [r[7] for r in group], color="#ad622d")
    latency.bar(x, [r[8] for r in group], color="#426b85")
    latency.set_xticks(x, [f"{r[1]/4:g}/{r[2]/4:g}" for r in group])
    for ax in axes[:, col]:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
axes[0, 0].set_ylabel("Returning turns (%)")
axes[1, 0].set_ylabel("Prior tokens recomputed")
axes[1, 0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
axes[2, 0].set_ylabel("Median resumed TTFT (ms)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
fig.supxlabel("Retained GPU / pinned host KV capacity (MiB)")
fig.savefig(folder / "capacity.png", dpi=180)
