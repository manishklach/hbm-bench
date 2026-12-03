"""Reproduce the H200 suite figures and median table from the archived report."""
import hashlib
from pathlib import Path
from statistics import median
import sys

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from hbm import rates, read_report

folder = root / "results/suite-h200"
path = folder / "report.json"
report = read_report(path)
hashes = {name: digest for digest, name in
          (line.split() for line in (folder / "hashes.txt").read_text().splitlines())}
if hashlib.sha256(path.read_bytes()).hexdigest() != hashes["report.json"] or report["engine_sha256"] != hashes["build/hbm-cuda"]:
    raise ValueError("Report or recorded engine digest differs from acquisition")
sizes = report["options"]["sizes"]
values = {(c["op"], c["mib"]): rates(c) for c in report["cells"]}
labels = {"read":"Read", "write":"Write", "copy":"COPY", "triad":"TRIAD", "stride32":"Stride-32",
          "gather":"Random gather", "chase":"Pointer chase", "h2d":"Host to device",
          "d2h":"Device to host", "d2d":"Device to device"}
def panel(ax, ops, unit, title):
    for op, marker, color in zip(ops, ["o","s","^","D"], ["#156278","#ae5018","#68549b","#527538"]):
        groups = [values[op,s] for s in sizes]
        m = [median(g) for g in groups]
        ax.errorbar(sizes, m, yerr=[[v-min(g) for v,g in zip(m,groups)], [max(g)-v for v,g in zip(m,groups)]],
                    fmt=marker+"-", capsize=4, color=color, label=labels[op])
    ax.set_xscale("log",base=2)
    ax.set(xticks=sizes,xticklabels=list(map(str,sizes)),xlabel="MiB per array",ylabel=unit,title=title)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y",alpha=.2)
    if len(ops)>1:
        ax.legend(fontsize=9)
for filename, panels in [
    ("bandwidth", [(["read","write","copy","triad"],"Effective GB/s","Sequential access"),
                   (["stride32","gather"],"Effective GB/s","Strided and indexed access")]),
    ("latency", [(["chase"],"ns/load","Single-thread dependent loads")]),
    ("transfers", [(["h2d","d2h"],"Payload GB/s","Pinned host transfers"),
                   (["d2d"],"Payload GB/s","Device-to-device transfer")])]:
    fig, axes = plt.subplots(1,len(panels),squeeze=False,figsize=(5*len(panels),4),layout="constrained")
    for ax, args in zip(axes.flat,panels):
        panel(ax,*args)
    fig.savefig(root/f"docs/blog/h200-suite-{filename}.png",dpi=180)
    plt.close(fig)
print("| Workload | Unit | 4 MiB | 64 MiB | 256 MiB |")
print("|---|---|---:|---:|---:|")
for op,label in labels.items():
    unit = "ns/load" if op=="chase" else "GB/s"
    print(f"| {label} | {unit} | "+" | ".join(f"{median(values[op,s]):,.2f}" for s in sizes)+" |")
