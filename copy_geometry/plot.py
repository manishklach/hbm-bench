"""Render throughput and the within-grid benefit of wider accesses from verified windows."""
from pathlib import Path

import matplotlib.pyplot as plt
from verify import verify

OUT = Path(__file__).resolve().parents[1] / "docs/blog"
GRIDS = [(256, "528 blocks × 256 threads", "#126b68"),
         (1024, "262,144 blocks × 1,024 threads", "#994516")]


def main():
    rows = verify(OUT.parents[1] / "results/copy-geometry/evidence")
    cells = {(r["copies"], r["threads"], r["width_bytes"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, copies in zip(axes, (1, 32, 100)):
        for i, (threads, label, color) in enumerate(GRIDS):
            for x, width in enumerate((4, 16)):
                cell = cells[copies, threads, width]
                y = cell["median_gbs"]
                lo, hi = cell["range_gbs"]
                pos = x + (i-.5)*.38
                ax.bar(pos, y, .36, color=color, label=label if x==0 else None)
                ax.errorbar(pos, y, yerr=[[y-lo],[hi-y]], fmt="none", ecolor="black", capsize=3)
                ax.text(pos,y+100,f"{y:,.0f}",ha="center",fontsize=8)
        ax.set(title=f"{copies} {'copy' if copies==1 else 'copies'} per window",
               xticks=[0,1], xticklabels=["Scalar FP32","float4"], ylim=(0,4400))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Effective read + write GB/s")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT/"h200-copy-grids.png",dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5,3.6),layout="constrained")
    for threads,label,color in GRIDS:
        gains=[100*(cells[n,threads,16]["median_gbs"]/cells[n,threads,4]["median_gbs"]-1)
               for n in (1,32,100)]
        ax.plot(range(3),gains,"o-",color=color,label=label)
        for x,y in enumerate(gains):
            ax.annotate(f"{y:.1f}%",(x,y),xytext=(0,6),textcoords="offset points",ha="center")
    ax.set(xticks=range(3),xticklabels=["1","32","100"],xlabel="Copies per timed window",
           ylabel="float4 gain over scalar (%)",ylim=(0,100),xlim=(-.15,2.15))
    ax.legend(loc="lower center",ncol=2,frameon=False,fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"h200-copy-width-gain.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
