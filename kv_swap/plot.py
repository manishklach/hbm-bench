"""Rebuild the H200 KV swap figure from the acquisition bundle."""
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from bench import MODES, verify

root = Path(__file__).resolve().parents[1]
bundle = root / "results/kv-swap-h200"
report = bundle / "report.json"
hashes = dict(line.split()[::-1] for line in (bundle / "swap.sha256").read_text().splitlines())
for path in (report, root / "kv_swap/bench.py"):
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
        raise ValueError(f"Acquisition hash mismatch for {path.name}")
data = json.loads(report.read_text())
verify(data)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, field, unit in zip(axes, ["ttft", "restore"], ["Resumed TTFT (ms)", "Restore bandwidth (GB/s)"]):
    for i, mode in enumerate(MODES):
        rows = [row for row in data["rows"] if row["mode"] == mode]
        values = ([(r["token_ns"] - r["ready_ns"]) / 1e6 for r in rows] if field == "ttft"
                  else [data["bytes"] / (1e6 * r["restore_ms"]) for r in rows if r["restore_ms"]])
        if values:
            ax.scatter([i + (j - 2.5) * 0.045 for j in range(len(values))], values,
                       color="#127481", s=24, zorder=3)
            ax.hlines(median(values), i - .22, i + .22, color="#203347")
            ax.annotate(f"{median(values):.2f}", (i, max(values)), xytext=(0, 7),
                        textcoords="offset points", ha="center")
        else:
            ax.text(i, .5, "No transfer", transform=ax.get_xaxis_transform(), ha="center")
    ax.set(xticks=range(3), xticklabels=["Resident", "On demand", "Prefetch"],
           xlim=(-.5, 2.5), ylabel=unit, ylim=(0, 105 if field == "ttft" else 65))
    ax.grid(axis="y", alpha=.2)
fig.savefig(root / "docs/blog/h200-kv-swap.png", dpi=180)
