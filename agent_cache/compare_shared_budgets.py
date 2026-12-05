"""Verify matched H200/B300 policy decisions and print returning-turn comparison."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from replay import BLOCK, CAPS
from shared_prefix import LENGTHS

here = Path(__file__).resolve().parent
root = here.parent / "results"
print("| GPU / host MiB (B300 JSON) | Prefix | Full hits / 48 | Any hits / 48 | Tokens saved / return | H200 TTFT ms | B300 TTFT ms |")
print("|---|---:|---:|---:|---:|---:|---:|")
for g,h in CAPS:
    key = f"blocks-{g}-{h}/report.json"
    reports = []
    for gpu in ("h200", "b300"):
        subprocess.run([sys.executable, str(here / "verify_shared.py"), "--gpu", gpu,
                        "--sweep-budget", str(g), str(h)], check=True, stdout=subprocess.DEVNULL)
        reports.append(json.loads((root / f"shared-budget-{gpu}" / key).read_bytes()))
    left, right = reports
    assert left["torch"] == right["torch"]
    stats = {}
    for a,b in zip(left["runs"], right["runs"], strict=True):
        assert (a["length"], a["shared"]) == (b["length"], b["shared"])
        for x,y in zip(a["rows"], b["rows"], strict=True):
            fields = ("session","turn","tick_ms","prior_blocks","gpu_blocks","host_blocks","recomputed_blocks")
            assert all(x[k] == y[k] for k in fields)
        rows, candidate = [[r for r in run["rows"] if r["turn"] > 1] for run in (a,b)]
        saved = [(r["gpu_blocks"] + r["host_blocks"]) * BLOCK for r in rows]
        stats[a["length"], a["shared"]] = (
            str(sum(r["recomputed_blocks"] == 0 for r in rows)), str(sum(v > 0 for v in saved)),
            f"{mean(saved):,.1f}", f"{median(r['ttft_ns'] for r in rows)/1e6:.3f}",
            f"{median(r['ttft_ns'] for r in candidate)/1e6:.3f}")
    for length in LENGTHS:
        pairs = [" / ".join(v) for v in zip(stats[length, False], stats[length, True])]
        print(f"| [{g/4:g} / {h/4:g}]({key}) | {length} | " + " | ".join(pairs) + " |")
