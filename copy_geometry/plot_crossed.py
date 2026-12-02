"""Replay the crossed H200 experiment and render its two bandwidth figures."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from verify import verify

root = Path(__file__).resolve().parents[1]
trial = root / "results/copy-block-threads"
rows = verify(trial / "evidence")
if rows != json.loads((trial / "packet.json").read_bytes()):
    raise ValueError("Archived summary differs from raw evidence")
for width, label in [(4, "scalar"), (16, "float4")]:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, copies in zip(axes, [1, 32, 100]):
        for blocks, color in [(528, "#006d77"), (262144, "#994520")]:
            pair = sorted((r for r in rows if (r["width_bytes"], r["blocks"], r["copies"])
                           == (width, blocks, copies)), key=lambda r: r["threads"])
            rates = [r["median_gbs"] for r in pair]
            ax.plot([0, 1], rates, "o-", color=color, label=f"{blocks:,} blocks")
            for x, v in enumerate(rates):
                ax.annotate(f"{v:,.0f}", (x, v), xytext=(0, 7), textcoords="offset points",
                            ha="center", color=color)
        ax.set(xticks=[0, 1], xticklabels=["256", "1,024"], xlim=(-.18, 1.18),
               ylim=(1800, 4550), xlabel="Threads per block",
               title=f"{copies} {'copy' if copies == 1 else 'copies'}")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Effective bandwidth (GB/s)")
    axes[-1].legend(loc="lower center", fontsize=8)
    fig.suptitle(f"H200  /  {label} COPY  /  median of repeats 2-8")
    fig.savefig(root / f"docs/blog/h200-crossed-{label}.png", dpi=160)
    plt.close(fig)
