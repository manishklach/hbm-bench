"""Verify both long trials and print matched nearest-rank returning-turn percentiles."""
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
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
            values.append(" / ".join(f"{times[(n*q+99)//100-1]/1e6:.3f}" for q in (50,95,99)) if n else "—")
        layout = "Shared" if left["shared"] else "Private"
        print(f"| {layout} | {kind} | {n} | {len({row[0] for row in records})} | {values[0]} | {values[1]} |")
