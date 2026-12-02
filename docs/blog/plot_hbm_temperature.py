"""Render HBM temperature versus payload bandwidth from the verified packet."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import thermal


def main():
    packet = thermal(ROOT / "results/thermal/evidence")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, pattern, color in zip(axes, ("COPY", "TRIAD"), ("#176963", "#98451a")):
        rows = [r for r in packet["repeats"] if r["pattern"] == pattern
                and r["array_mib"] == 1024 and r["launches"] == 2048 and r["repeat"] > 1
                and r["fixed_mem_mhz"] == 3201 and r["median_polled_hbm_c"] is not None]
        for r in rows:
            x, y = r["median_polled_hbm_c"], r["effective_gbs"]
            ax.scatter(x, y, color=color)
            # Alternate label placement for adjacent repeat IDs at the same temperature.
            offset = 7 if r["repeat"] % 2 else -12
            ax.annotate(str(r["repeat"]), (x, y), xytext=(6, offset),
                        textcoords="offset points", fontsize=8)
        ax.set(title=pattern, xlabel="Median HBM temperature during repeat (°C)",
               ylabel="Effective payload bandwidth (GB/s)")
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.margins(x=.16, y=.27)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("H200 at 3,201 MHz memory clock · points labelled by repeat")
    fig.savefig(Path(__file__).with_name("h200-hbm-temperature.png"), dpi=160)


if __name__ == "__main__":
    main()
