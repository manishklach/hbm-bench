"""Render H200 wait-sweep samples and medians from the acquisition files."""
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from wait_sweep import WAITS_MS, bench

root = Path(__file__).resolve().parents[1]
bundle = root / "results/kv-wait-h200"
for line in (bundle / "sha256.txt").read_text().splitlines():
    digest, name = line.split()
    path = root / "kv_swap" / Path(name).name if name.startswith("../") else bundle / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Acquisition digest mismatch for {name}")

fig, (ttft, rate) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
reports = [json.loads((bundle / f"wait-{wait}.json").read_text()) for wait in WAITS_MS]
for mode, label, color, marker in zip(bench.MODES, ["Resident", "On demand", "Prefetch"],
                                      ["#393952", "#be5024", "#087678"], ["o", "^", "s"]):
    for ax in (ttft, rate):
        if ax is rate and mode == "resident":
            continue
        mids = []
        for wait, report in zip(WAITS_MS, reports):
            rows = [row for row in report["rows"] if row["mode"] == mode]
            values = ([(r["token_ns"] - r["ready_ns"]) / 1e6 for r in rows] if ax is ttft else
                      [report["bytes"] / (1e6 * r["restore_ms"]) for r in rows])
            ax.scatter([wait] * len(rows), values, color=color, alpha=.32, s=13, marker=marker)
            mids.append(median(values))
        ax.plot(WAITS_MS, mids, label=label, color=color, marker=marker, markersize=4)
for ax in (ttft, rate):
    ax.axvspan(75, 79, color="#6c7181", alpha=.12)
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="center right" if ax is ttft else "best")
ttft.set(ylabel="Resumed TTFT (ms)", title="32K FP16 KV on H200 · points are trials, lines join medians")
rate.set(xlabel="Nominal tool wait (ms)", ylabel="Restore bandwidth (GB/s)",
         title="Pinned RAM → GPU · resident performs no transfer", xticks=WAITS_MS)
rate.tick_params(axis="x", labelrotation=40)
fig.savefig(root / "docs/blog/h200-kv-wait-sweep.png", dpi=180)
