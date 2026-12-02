"""Plot each steady long-window repeat at the observed fixed memory clock."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt

from thermal import thermal


def main(bundle,output):
    packet=thermal(bundle)
    clock=packet["config"]["max_mem_mhz"]["value"]
    rows=[r for r in packet["repeats"] if r["array_mib"]==1024 and r["launches"]==2048
          and r["repeat"]>1 and r["fixed_mem_mhz"]==clock]
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained",sharey="row")
    for pair,pattern in zip(axes,("COPY","TRIAD")):
        for ax,key,label in zip(pair,("median_polled_hbm_c","median_polled_gpu_c"),("HBM","GPU")):
            points=[r for r in rows if r["pattern"]==pattern and r[key] is not None]
            ax.scatter([r[key] for r in points],[r["effective_gbs"] for r in points],
                       color="#186b68" if pattern=="COPY" else "#a34e21",alpha=.75)
            ax.set(xlabel=f"Median polled {label} temperature (°C)",ylabel=f"{pattern} payload GB/s")
            ax.ticklabel_format(axis="y",useOffset=False)
            ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"H200 · 1 GiB per array · 2,048 launches · {clock} MHz memory clock")
    fig.savefig(output,dpi=160)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
