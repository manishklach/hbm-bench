"""Plot matched H200 and B300 suite reports, checking acquisition hashes first."""
import hashlib
from pathlib import Path
from statistics import median
import sys

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from hbm import rates, read_report

sizes = [4, 64, 256]
series = []
for folder, label in [("suite-h200", "H200"), ("suite-b300", "B300 SXM6 AC")]:
    path = root / "results" / folder / "report.json"
    report = read_report(path)
    hashes = dict(line.split()[::-1] for line in path.with_name("hashes.txt").read_text().splitlines())
    if (hashlib.sha256(path.read_bytes()).hexdigest() != hashes["report.json"]
            or report["engine_sha256"] != hashes["build/hbm-cuda"]):
        raise ValueError(f"Acquisition digest mismatch for {label}")
    series.append((label, {(c["op"], c["mib"]): rates(c) for c in report["cells"]}))

for name, ops, unit in [
    ("bandwidth", ["read", "write", "copy", "triad", "stride32", "gather"], "Effective GB/s"),
    ("latency", ["chase"], "ns/load"),
    ("transfers", ["h2d", "d2h", "d2d"], "Payload GB/s"),
]:
    cols = min(3, len(ops))
    rows = len(ops) // cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(4 * cols + 1, 3.7 * rows),
                             layout="constrained")
    for ax, op in zip(axes.flat, ops):
        for (label, values), offset, color, marker in zip(
                series, [-0.043, 0.043], ["#145779", "#b84a19"], ["o", "s"]):
            groups = [values[op, size] for size in sizes]
            mids = [median(group) for group in groups]
            ax.errorbar([i + offset for i in range(3)], mids,
                        yerr=[[v - min(g) for v, g in zip(mids, groups)],
                              [max(g) - v for v, g in zip(mids, groups)]],
                        fmt=marker + "-", color=color, capsize=3, label=label)
        ax.set(xticks=range(3), xticklabels=sizes, xlabel="MiB per array", ylabel=unit,
               title=op.upper(), ylim=(0, None), xlim=(-0.2, 2.2))
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(root / f"docs/blog/b300-h200-{name}.png", dpi=160)
    plt.close(fig)
