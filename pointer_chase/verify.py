"""Replay checks for the archived H200 pointer-chase sweep (Python 3)."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

folder = Path(__file__).resolve().parents[1] / "results/pointer-chase/evidence"
expected = {"revision.txt", "compiler.txt", "device.csv", "chase.sass", "windows.ndjson"}
lines = (folder / "SHA256SUMS").read_text().splitlines()
assert len(lines) == len(expected)
assert {p.name for p in folder.iterdir()} == expected | {"SHA256SUMS"}
for line in lines:
    digest, name = line.split(maxsplit=1)
    expected.remove(name)
    assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
assert "LDG" in (folder / "chase.sass").read_text()
device, *rows = map(json.loads, (folder / "windows.ndjson").read_text().splitlines())
assert device == {"gpu": "NVIDIA H200", "l2_bytes": 60 * 2**20, "node_bytes": 32}
sizes = [4,16,32,48,56,60,64,72,96,128,192]
assert [(r["mib"],r["rep"]) for r in rows] == [(m,i) for m in sizes for i in range(6)]
print("| MiB | Median ns/load | Min-max ns/load | SM MHz | Memory MHz | HBM C |")
print("|---:|---:|---:|---:|---:|---:|")
for size in sizes:
    rates = []
    sensors = {k: [] for k in ("sm_mhz","mem_mhz","hbm_c")}
    for r in (r for r in rows if r["mib"] == size):
        count = size * 2**20 // 32
        assert r["loads"] == count-1 and 0 <= r["actual"] == r["expected"] < count
        assert math.isfinite(r["ms"]) and r["ms"] > 0
        assert r["before"]["read_end_us"] <= r["after"]["read_start_us"]
        for name, values in sensors.items():
            for side in ("before","after"):
                obs = r[side][name]
                assert obs["status"] == 0 and obs["value"] > 0
                if r["rep"]:
                    values.append(obs["value"])
        if r["rep"]:
            rates.append(1e6*r["ms"]/r["loads"])
    spans = [str(min(v)) if min(v)==max(v) else f"{min(v)}-{max(v)}" for v in sensors.values()]
    print(f"| {size} | {median(rates):.1f} | {min(rates):.1f}-{max(rates):.1f} | " + " | ".join(spans) + " |")
