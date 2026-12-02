"""Verify this permission-limited H200 profile and print steady-repeat medians."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

folder = Path(__file__).resolve().parents[1] / "results/copy-profile/evidence"
inventory = {}
for line in (folder / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    assert name not in inventory
    inventory[name] = digest
assert set(inventory) == {p.name for p in folder.iterdir()} - {"SHA256SUMS"}
for name, digest in inventory.items():
    assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
assert "ERR_NVGPUCTRPERM" in (folder / "ncu-0.csv").read_text()
print("| Blocks | Threads | Width | Copies | Effective GB/s | GPM samples / 7 | Occupancy % | DRAM BW % |")
print("|---:|---:|---|---:|---:|---:|---:|---:|")
for cell in range(8):
    blocks = 262144 if cell >= 4 else 528
    threads = 1024 if cell & 2 else 256
    width = 16 if cell & 1 else 4
    for prefix, copies, repeats in [("baseline",32,2), ("gpm",32,9), ("extended",512,9)]:
        dev, *rows = map(json.loads,(folder / f"{prefix}-{cell}.jsonl").read_text().splitlines())
        assert dev["model"] == "NVIDIA H200" and dev["array_bytes"] == 2**30
        assert len(rows) == repeats
        for i, row in enumerate(rows):
            assert (row["blocks"], row["threads"], row["width"], row["copies"], row["repeat"]) == (blocks, threads, width, copies, i)
            assert row["correct"] is True and row["event_ms"] > 0
        if prefix == "baseline":
            continue
        samples = {}
        with (folder / f"{prefix}-{cell}.csv").open() as stream:
            for c, rep, occ, dram in csv.reader(stream):
                assert int(c) == cell and 0 <= int(rep) < repeats and int(rep) not in samples
                assert 0 <= float(occ) <= 100 and 0 <= float(dram) <= 100
                samples[int(rep)] = float(occ), float(dram)
        steady = [v for i,v in samples.items() if i >= 2]
        if prefix == "extended":
            assert len(steady) == 7
        rate = median(2**31 * copies / (r["event_ms"] * 1e6) for r in rows[2:])
        values = [f"{median(col):.1f}" for col in zip(*steady)] if steady else ["n/a", "n/a"]
        print(f"| {blocks:,} | {threads:,} | {width} B | {copies} | {rate:,.1f} | {len(steady)} | " + " | ".join(values) + " |")
