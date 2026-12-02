"""Replay checks for the archived H200 pointer-chase sweep (Python 3)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("--page-local", action="store_true", help="replay both locality arms")
parser.add_argument("--region-sweep", action="store_true")
parser.add_argument("--interleave", action="store_true")
parser.add_argument("--interleave-fine", action="store_true")
args = parser.parse_args()
paired = args.page_local
sweep = args.region_sweep
trial = "page-local" if paired else "pointer-chase"
if sweep:
    trial = "region-sweep"
if args.interleave or args.interleave_fine:
    trial = "interleave-fine" if args.interleave_fine else "interleave"
folder = Path(__file__).resolve().parents[1] / "results" / trial / "evidence"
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
if args.interleave or args.interleave_fine:
    sizes = [128]
    for r in rows:
        k = r["k"]
        assert r["page_bytes"] == 4096 and r["pattern"] == ("interleave" if k else "random")
        count = 128 * 32768
        if k:
            full, tail = divmod(count//128, k)
            matches = full*k*127
            if tail and k%tail == 0:
                matches += max(0, tail*128-k)
            assert r["reuse_matches"] == matches
            assert r["cycle_page_crossings"] == (count if k>1 else count//128)
        else:
            assert r["cycle_page_crossings"] > 0.99*count
        r["pattern"] = str(k) if k else "random"
groups = []
for i,size in enumerate(sizes):
    arms = ["random"]
    if paired:
        arms = ["random","page-local"] if i%2==0 else ["page-local","random"]
    if sweep:
        labels = ["random","4KiB","64KiB","2MiB"]
        arms = [labels[(i+j)%4] for j in range(4)]
    if args.interleave or args.interleave_fine:
        arms = "64 1 4096 8 32768 2 256 random 16 1024 4 8192 32 512 128 2048 16384".split()
    if args.interleave_fine:
        arms = "12288 1 9216 15360 10240 16384 random 13312 8192 14336 11264".split()
    groups.extend((size,arm) for arm in arms)
assert [(r["mib"],r.get("pattern","random"),r["rep"]) for r in rows] == [
    (size,arm,rep) for size,arm in groups for rep in range(13 if args.interleave_fine else 6)]
print("| MiB | Pattern | Median ns/load | Min-max ns/load | SM MHz | Memory MHz | HBM C |")
print("|---:|---|---:|---:|---:|---:|---:|")
for size,arm in groups:
    rates = []
    sensors = {k: [] for k in ("sm_mhz","mem_mhz","hbm_c")}
    for r in (r for r in rows if r["mib"] == size and r.get("pattern","random")==arm):
        count = size * 2**20 // 32
        if paired or sweep:
            region = {"64KiB":65536,"2MiB":2097152}.get(arm,4096)
            assert r["page_bytes"] == region
            crossings = r["cycle_page_crossings"]
            if arm!="random":
                assert crossings == count*32//region
            else:
                assert 0.99*count < crossings <= count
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
    print(f"| {size} | {arm} | {median(rates):.1f} | {min(rates):.1f}-{max(rates):.1f} | " + " | ".join(spans) + " |")
