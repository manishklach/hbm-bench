"""Replay the fixed-footprint sweep and plot dependent-load latency."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here.parent
parser = argparse.ArgumentParser()
parser.add_argument("--fine", action="store_true")
fine = parser.parse_args().fine
trial = "interleave-fine" if fine else "interleave"
subprocess.run([sys.executable, str(here / "verify.py"), "--" + trial], check=True)
source = root / "results" / trial / "evidence/windows.ndjson"
device, *windows = map(json.loads, source.read_bytes().splitlines())
samples = defaultdict(list)
for row in windows:
    if row["rep"] > 0:
        samples[row["k"]].append(1e6 * row["ms"] / row["loads"])

random_latency = median(samples.pop(0))
local_latency = median(samples[1])
counts = sorted(k for k in samples if not fine or k > 1)
centers = [median(samples[k]) for k in counts]
errors = [[m - min(samples[k]) for k, m in zip(counts, centers)],
          [max(samples[k]) - m for k, m in zip(counts, centers)]]
fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
if not fine:
    ax.set_xscale("log", base=2)
    ax.axvspan(8192, 16384, color="#eee5ce", zorder=0)
ax.axhline(random_latency, color="#ac5119", linestyle="--",
           label=f"Fully random control ({random_latency:.1f})")
ax.axhline(local_latency, color="#505873", linestyle=":",
           label=f"Region-local control ({local_latency:.1f})")
ax.errorbar(counts, centers, yerr=errors, fmt="o-", color="#006b71", capsize=3,
            label="Interleaved median and repeat range")
for k, offset in [(8192, (-35, 10)), (16384, (-45, 10))]:
    value = median(samples[k])
    ax.annotate(f"{value:.1f}", (k, value), xytext=offset, textcoords="offset points")
ticks = counts if fine else [1, 4, 16, 64, 256, 1024, 4096, 8192, 16384, 32768]
ax.set(xticks=ticks, xticklabels=[f"{x:,}" for x in ticks], ylabel="Latency (ns/load)",
       xlabel="Nominal 4 KiB regions in rotation" if fine else "4 KiB regions in rotation (log scale)", title="H200 dependent loads at a fixed 128 MiB footprint")
ax.set_ylim(233, 331)
ax.legend(loc="upper left", bbox_to_anchor=(0, .84))
ax.grid(axis="y", alpha=.2)
fig.savefig(root / f"docs/blog/h200-{trial}.png", dpi=180)
