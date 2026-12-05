"""Verify the paired sweeps and export empirical returning-turn latency quantiles."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from replay import CAPS
from shared_prefix import LENGTHS

here = Path(__file__).resolve().parent
results = here.parent / "results"
out = results / "shared-budget-tails"
out.mkdir(exist_ok=True)
subprocess.run([sys.executable, str(here / "compare_shared_budgets.py")], check=True,
               stdout=subprocess.DEVNULL)

def quantiles(values):
    if not values:
        return ["", "", ""]
    ordered = sorted(values)
    return [f"{ordered[(len(values)*percent + 99)//100 - 1]/1e6:.6f}"
            for percent in (50, 95, 99)]


with (out / "resumed-ttft.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["gpu", "gpu_mib", "host_mib", "initial_tokens", "hit_class"] +
                    [f"{arm}_{field}" for arm in ("private", "shared")
                     for field in ("n", "p50_ms", "p95_ms", "p99_ms")])
    for gpu in ("h200", "b300"):
        total = 0
        for g, h in CAPS:
            report = results / f"shared-budget-{gpu}/blocks-{g}-{h}/report.json"
            runs = json.loads(report.read_bytes())["runs"]
            for length in LENGTHS:
                groups = {}
                for shared in (False, True):
                    run, = [r for r in runs if (r["length"], r["shared"]) == (length, shared)]
                    samples = {name: [] for name in ("all", "full", "partial", "miss")}
                    for row in run["rows"]:
                        if row["turn"] == 1:
                            continue
                        reused = row["gpu_blocks"] + row["host_blocks"]
                        kind = "full" if reused == row["prior_blocks"] else "partial" if reused else "miss"
                        samples[kind].append(row["ttft_ns"])
                        samples["all"].append(row["ttft_ns"])
                    assert len(samples["all"]) == sum(len(samples[k]) for k in ("full","partial","miss")) == 48
                    total += 48
                    groups[shared] = samples
                for kind in ("all", "full", "partial", "miss"):
                    fields = []
                    for shared in (False, True):
                        values = groups[shared][kind]
                        fields.extend([len(values), *quantiles(values)])
                    writer.writerow([gpu, g//4, h//4, length, kind, *fields])
        assert total == 2304
