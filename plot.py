"""Plot the replayed pilot evidence. Requires Matplotlib."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from verify import packet


def plot(folder, output):
    data = packet(folder)
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for pattern, color, arrays in [("COPY","#186b68",2),("TRIAD","#a34e21",3)]:
        rows=[c for c in data["conditions"] if c["sweep"]==1 and c["pattern"]==pattern]
        sweep=sorted((c for c in rows if c["launches"]==32),key=lambda c:c["array_mib"])
        axes[0].plot([arrays*c["array_mib"] for c in sweep],
                     [c["median_gbs"]/1000 for c in sweep], "o-",label=pattern,color=color)
        for c in rows:
            if c["array_mib"]==1024 and c["gpm_valid"]:
                axes[1].scatter(c["median_window_ms"],c["median_gpm_pct"],color=color,
                                marker="s" if pattern=="COPY" else "o")
    axes[0].axvline(data["device"]["l2_bytes"]/2**20,color="#555555",ls=":",label="L2 capacity")
    axes[0].set(xscale="log",xlabel="Active array footprint (MiB)",ylabel="Effective TB/s",
                title="Working-set sweep")
    axes[0].legend(frameon=False)
    axes[1].set(xscale="log",xlabel="Median CUDA-event window (ms)",ylabel="GPM DRAM bandwidth (%)",
                title="One GiB per array")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(output,dpi=160)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.bundle,args.output)
