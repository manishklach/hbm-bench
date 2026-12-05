"""Draw one figure per verified cache budget from the resumed TTFT CSV."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parents[1] / "results/shared-budget-tails"
with (folder / "resumed-ttft.csv").open() as stream:
    rows = list(csv.DictReader(stream))
styles = [("h200", "private", "#934519", "o"), ("b300", "private", "#934519", "x"),
          ("h200", "shared", "#066f78", "o"), ("b300", "shared", "#066f78", "x")]
for gpu_mib, host_mib in dict.fromkeys((r["gpu_mib"], r["host_mib"]) for r in rows):
    cells = {(int(r["initial_tokens"]), r["hit_class"], r["gpu"]): r for r in rows
             if (r["gpu_mib"], r["host_mib"]) == (gpu_mib, host_mib)}
    fig, axes = plt.subplots(4, 4, figsize=(13, 9.5), sharex=True, sharey="row",
                             layout="constrained")
    for i, kind in enumerate(("all", "full", "partial", "miss")):
        for j, length in enumerate((512, 1024, 2048, 4096)):
            ax = axes[i, j]
            counts = []
            for gpu, arm, color, marker in styles:
                cell = cells[length, kind, gpu]
                n = int(cell[f"{arm}_n"])
                assert n == int(cells[length, kind, "h200"][f"{arm}_n"])
                if gpu == "h200":
                    counts.append(str(n))
                if n:
                    values = [float(cell[f"{arm}_p{q}_ms"]) for q in (50, 95, 99)]
                    ax.plot(range(3), values, color=color, marker=marker, fillstyle="none",
                            linestyle="-" if gpu == "h200" else "--", linewidth=1.4)
            ax.set_title(f"{length:,} tokens   ·   n {' / '.join(counts)}", fontsize=9)
            ax.set_xticks(range(3), ["p50", "p95", "p99"])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.2)
            if j == 0:
                ax.set_ylabel(f"{kind.capitalize()} returns\nTTFT (ms)")
    handles = [Line2D([], [], color=c, marker=m, fillstyle="none",
                      linestyle="-" if g == "h200" else "--",
                      label=f"{g.upper()} {a}") for g,a,c,m in styles]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.suptitle(f"Resumed TTFT · {gpu_mib} MiB GPU / {host_mib} MiB host KV\n"
                 "n = private / shared returning turns per GPU")
    fig.savefig(folder / f"tails-{gpu_mib}-{host_mib}.png", dpi=160)
    plt.close(fig)
