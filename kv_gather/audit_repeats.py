"""Replay four KV-gather bundles and audit their timed launches in acquisition order."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from verify import verify

root = Path(__file__).resolve().parents[1]
names = ["kv-gather", "kv-gather-replica", "kv-gather-b300", "kv-gather-b300-replica"]
labels = ["H200 #1", "H200 #2", "B300 #1", "B300 #2"]
styles = [("#30649a", "o", "-"), ("#64813a", "^", "--"),
          ("#75569a", "s", ":"), ("#b74720", "D", "-")]
runs = []
for name in names:
    trial = root / "results" / name
    summary = verify(trial / "evidence")
    if summary != json.loads((trial / "summary.json").read_bytes()):
        raise ValueError(f"Published medians or repeat ranges differ in {name}")
    raw = map(json.loads, (trial / "evidence/windows.ndjson").read_bytes().splitlines())
    timed = [r for r in raw if r["rep"] > 0]
    runs.append([[1e6*r["ms"]/r["tokens"] for r in timed[i:i+8]] for i in range(0,128,8)])

for batch_index, batch in enumerate((32, 128)):
    fig, axes = plt.subplots(4, 2, sharex=True, sharey=True, figsize=(10, 9), layout="constrained")
    fig.suptitle(f"Batch {batch}   |   KV gather time per row, in collection order")
    batch_cells = range(8*batch_index, 8*batch_index+8)
    for cell, ax in zip(batch_cells, axes.flat):
        meta = summary[cell]
        ax.set_title(f"{meta['block_tokens']:,} tokens/block  ·  {meta['layout']}  ·  {meta['format'].upper()}", fontsize=10)
        for data, label, (color, marker, line) in zip(runs, labels, styles):
            ax.plot(range(1,9), data[cell], label=label, color=color, marker=marker,
                    linestyle=line, markersize=4, linewidth=1.3, markerfacecolor="none")
        ax.grid(axis="y", alpha=.25)
        ax.set_xticks(range(1,9))
    axes[0,0].legend(fontsize=8, ncol=2)
    fig.supxlabel("Measured repeat   (warm-up excluded)")
    fig.supylabel("CUDA-event time per gathered KV row (ns/token)")
    fig.savefig(root / f"docs/blog/kv-repeat-batch-{batch}.png", dpi=160)
    plt.close(fig)

    first, second = runs[2:]
    ratios = [median(second[i])/median(first[i]) for i in batch_cells]
    print(f"Batch {batch}: B300 #2 / #1 cell median ratios {min(ratios):.3f} to {max(ratios):.3f}")
    print("Slower at matched repeat position:", sum(a>b for i in batch_cells for a,b in zip(second[i],first[i])), "/ 64")
    print("Disjoint ranges (#2 entirely slower):", sum(min(second[i])>max(first[i]) for i in batch_cells), "/ 8")
    print("Slower after excluding first repeat:", sum(median(second[i][1:])>median(first[i][1:]) for i in batch_cells), "/ 8")
    print("Slower after dropping slowest repeat on each GPU:", sum(median(sorted(second[i])[:-1])>median(sorted(first[i])[:-1]) for i in batch_cells), "/ 8")
    for start in (0, 4):
        # Convert the per-row time difference to microseconds per kernel launch.
        deltas = [(median(second[i][start:])-median(first[i][start:]))*batch*512/1000
                  for i in batch_cells]
        print(f"Repeats {start+1}-8: B300 extra us/launch {min(deltas):.2f} to {max(deltas):.2f}")
    for label, data in zip(labels, runs):
        changes = [100*(median(data[i][4:])/median(data[i][:4])-1) for i in batch_cells]
        print(label, "later vs earlier four: median cell change %", round(median(changes),1),
              "range", round(min(changes),1), round(max(changes),1), "positive cells",sum(d>0 for d in changes))
