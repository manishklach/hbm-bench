"""Verify both long trials and print matched nearest-rank returning-turn percentiles."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plot", action="store_true", help="also render the verified percentile figure")
args = parser.parse_args()
series = {}
reports = []
for gpu in ("h200", "b300"):
    subprocess.run([sys.executable, str(here / "verify_long_tail.py"), "--gpu", gpu],
                   check=True, stdout=subprocess.DEVNULL)
    reports.append(json.loads((here.parent / f"results/long-tail-{gpu}/report.json").read_bytes()))
assert reports[0]["torch"] == reports[1]["torch"]

print("| Layout | Hit class | Returns | Sessions | H200 p50 / p95 / p99 ms | B300 p50 / p95 / p99 ms |")
print("|---|---|---:|---:|---:|---:|")
for left, right in zip(reports[0]["runs"], reports[1]["runs"], strict=True):
    assert left["shared"] == right["shared"]
    groups = {kind: [] for kind in ("all", "full", "partial", "miss")}
    for a, b in zip(left["rows"], right["rows"], strict=True):
        fields = ("session", "turn", "tick_ms", "gpu_blocks", "host_blocks", "prior_blocks", "recomputed_blocks")
        assert all(a[k] == b[k] for k in fields)
        if a["turn"] == 1:
            continue
        missing = a["recomputed_blocks"]
        kind = "full" if missing == 0 else "miss" if missing == a["prior_blocks"] else "partial"
        sample = (a["session"], a["ttft_ns"], b["ttft_ns"])
        groups["all"].append(sample)
        groups[kind].append(sample)
    for kind, records in groups.items():
        n = len(records)
        values = []
        for device in (1, 2):
            times = sorted(row[device] for row in records)
            ms = [times[(n*q+99)//100-1]/1e6 for q in (50,95,99)] if n else []
            series[kind, device, left["shared"]] = (n, ms)
            values.append(" / ".join(f"{value:.3f}" for value in ms) if n else "—")
        layout = "Shared" if left["shared"] else "Private"
        print(f"| {layout} | {kind} | {n} | {len({row[0] for row in records})} | {values[0]} | {values[1]} |")

if args.plot:
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(4, 2, figsize=(9, 10), sharey="row", layout="constrained")
    for i, kind in enumerate(("all", "full", "partial", "miss")):
        for j, model in enumerate(("H200", "B300 SXM6 AC")):
            ax = panels[i, j]
            counts = []
            for shared, label, offset, color in [(False, "Private", -.18, "#525687"),
                                                 (True, "Shared", .18, "#08796e")]:
                n, ms = series[kind, j+1, shared]
                counts.append(f"{label} n={n:,}")
                if ms:
                    ax.bar([x + offset for x in range(3)], ms, width=.34, color=color, label=label)
            ax.set_title(f"{model} · {kind} returns\n" + "    ".join(counts), fontsize=10)
            ax.set_xticks(range(3), ["p50", "p95", "p99"])
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel("Resumed TTFT (ms)")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    fig.savefig(here.parent / "results/long-tail-b300/paired-hit-class-tails.png", dpi=180)
