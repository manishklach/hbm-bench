"""Plot matched COPY medians and repeat ranges from the archived windows."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from verify import verify


def main(bundle, output):
    rows=verify(bundle)
    fig, axes=plt.subplots(1,3,figsize=(11,4),layout="constrained",sharey=True)
    for ax,count in zip(axes,(1,32,100)):
        for driver,offset,marker,color in [("event",-.14,"o","#186b68"),
                ("babel",0,"s","#a34e21"),("bandwidthTest",.14,"^","#34384d")]:
            pts=[r for r in rows if r["count"]==count and r["driver"]==driver]
            x=[("scalar","vector","dtod").index(r["path"])+offset for r in pts]
            y=[r["median_gbs"] for r in pts]
            bounds=[[abs(r["median_gbs"]-r["range_gbs"][i]) for r in pts] for i in (0,1)]
            ax.errorbar(x,y,yerr=bounds,fmt=marker,color=color,capsize=3,
                        label={"event":"HBM Bench (CUDA events)", "babel":"BabelStream (host clock)",
                               "bandwidthTest":"NVIDIA bandwidthTest"}[driver])
        ax.set(title=f"{count} copies / window",xticks=[0,1,2],xticklabels=["Scalar","Vector","D2D"],
               xlim=(-.45,2.45))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Effective GB/s (read + write)")
    fig.suptitle("H200 COPY · 1 GiB per array · median and range of repeats 2–8")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(output,dpi=160)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
