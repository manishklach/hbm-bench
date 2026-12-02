"""Rebuild the H200 latency figure after replaying the archived sweep."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here.parent
subprocess.run([sys.executable, str(here / "verify.py")], check=True)
device, *rows = map(json.loads, (root / "results/pointer-chase/evidence/windows.ndjson").read_text().splitlines())
sizes = sorted({r["mib"] for r in rows})
latencies, temperatures = [], []
clocks = {"sm_mhz": [], "mem_mhz": []}
for size in sizes:
    measured = [r for r in rows if r["mib"] == size and r["rep"] > 0]
    latencies.append([1e6*r["ms"]/r["loads"] for r in measured])
    sensors = [r[side] for r in measured for side in ("before", "after")]
    temperatures.append([s["hbm_c"]["value"] for s in sensors])
    for key in clocks:
        clocks[key].extend(s[key]["value"] for s in sensors)

fig, (ax, temp) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained",
                               gridspec_kw={"height_ratios": [3, 1]})
center = [median(v) for v in latencies]
ax.errorbar(sizes, center, yerr=[[m-min(v) for m,v in zip(center,latencies)],
                                [max(v)-m for m,v in zip(center,latencies)]],
            fmt="o-", color="#006b71", capsize=3)
ax.set(ylabel="Median latency (ns/load)", title="One dependent load at a time on H200")
boundary = device["l2_bytes"] / 2**20
for panel in (ax,temp):
    panel.axvline(boundary, color="#ac5429", linestyle="--", label=f"Reported L2 capacity ({boundary:g} MiB)")
    panel.grid(axis="y", alpha=.2)
ax.legend(loc="lower right")
for x,v in zip(sizes,temperatures):
    temp.plot([x,x], [min(v),max(v)], "o-", color="#814460", markersize=4)
temp.set(yticks=[29,30], ylim=(28.6,30.5), ylabel="HBM (°C)", xlabel="Node-array footprint (MiB)",
         xticks=[4,16,32,48,60,72,96,128,160,192])
def span(values):
    return str(min(values)) if min(values)==max(values) else f"{min(values)}–{max(values)}"
temp.set_title(f"Endpoint readings   ·   SM {span(clocks['sm_mhz'])} MHz   ·   Memory {span(clocks['mem_mhz'])} MHz",
               fontsize=10, loc="left")
fig.savefig(root / "docs/blog/h200-pointer-chase.png", dpi=180)
