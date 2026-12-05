"""Rebuild partial-prefix tables and plots from the two verified archives."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from replay import BLOCK
from verify import verify

root = Path(__file__).resolve().parents[1] / "results"
out = root / "agent-cache-partial"
out.mkdir(exist_ok=True)
classes = ("full", "partial", "miss")
by_length = defaultdict(list)
by_budget = defaultdict(list)
by_class = defaultdict(list)
turns = {}
for gpu in ("h200", "b300"):
    folder = root / f"agent-cache-{gpu}"
    verify(folder)
    for run in json.loads((folder / "report.json").read_text())["runs"]:
        sessions = run["sessions"]
        capacity = (run["gpu_capacity_blocks"] / 4, run["host_capacity_blocks"] / 4)
        for r in run["rows"]:
            prior = r["prior_blocks"] * BLOCK
            saved = (r["gpu_blocks"] + r["host_blocks"]) * BLOCK
            assert saved == prior - r["recomputed_blocks"] * BLOCK
            kind = "full" if saved == prior else "miss" if saved == 0 else "partial"
            key = (sessions, capacity, r["session"], r["turn"])
            if gpu == "h200":
                assert key not in turns
                turns[key] = (prior, saved)
                by_length[sessions, prior].append(kind)
                by_budget[sessions, capacity].append(saved)
            else:
                assert turns.pop(key) == (prior, saved)
            by_class[gpu, sessions, kind].append(r["ttft_ns"] / 1e6)
assert not turns


def table(name, header, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


table("prefix-length.csv", "sessions prior_tokens partial observations partial_pct",
      ((s, p, a.count("partial"), len(a), 100*a.count("partial")/len(a))
       for (s, p), a in sorted(by_length.items())))
table("tokens-saved.csv", "sessions gpu_mib host_mib observations total_saved mean_saved_per_turn",
      ((s, *cap, len(a), sum(a), mean(a)) for (s, cap), a in by_budget.items()))
table("ttft.csv", "gpu sessions class observations median_ms min_ms max_ms",
      ((gpu, s, k, len(a), median(a), min(a), max(a))
       for (gpu, s, k), a in sorted(by_class.items())))

fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey="row", layout="constrained")
for col, sessions in enumerate((4, 12)):
    lengths, savings, latency = axes[:, col]
    lengths.set_title(f"{sessions} sessions")
    for (s, p), a in sorted(by_length.items()):
        if s == sessions:
            pct = 100*a.count("partial")/len(a)
            lengths.plot(p, pct, "o", color="#166866")
            lengths.annotate(f"{a.count('partial')}/{len(a)}", (p, pct), xytext=(0, 6),
                             textcoords="offset points", ha="center", fontsize=8)
    lengths.set(xlabel="Prior prefix length (tokens)", ylim=(-2, None))
    lengths.margins(y=.35, x=.08)
    groups = [(cap, a) for (s, cap), a in by_budget.items() if s == sessions]
    savings.bar([f"{g:g}/{h:g}" for (g,h), _ in groups], [mean(a) for _,a in groups], color="#166866")
    savings.set_xlabel("GPU / host KV capacity (MiB)")
    for gpu, dx, color in [("h200", -.17, "#405c91"), ("b300", .17, "#b26230")]:
        for i, kind in enumerate(classes):
            a = by_class[gpu, sessions, kind]
            latency.scatter([i+dx]*len(a), a, color=color, s=8, alpha=.18)
            latency.plot(i+dx, median(a), marker="_", markersize=16, markeredgewidth=3,
                         color=color, label=gpu.upper() if i==0 else None)
    latency.set_xticks(range(3), [f"{k}\nn={len(by_class['h200', sessions, k])}" for k in classes])
    latency.set_xlabel("Hit class · observations per GPU")
    for ax in axes[:, col]:
        ax.grid(axis="y", alpha=.18)
axes[0,0].set_ylabel("Partial-hit rate (%)")
axes[1,0].set_ylabel("Mean prior tokens saved / turn")
axes[2,0].set_ylabel("Resumed TTFT (ms)")
latency.legend()
fig.savefig(out / "partial-prefix.png", dpi=180)
