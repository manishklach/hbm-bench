"""Verify the 256-session archive, reconstruct both tiers and summarize return latency."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import shared_prefix as protocol

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", choices=("h200", "b300"), default="h200")
gpu = parser.parse_args().gpu
folder = here.parent / f"results/long-tail-{gpu}"
hashes = dict(line.split()[::-1] for line in (folder / "hashes.txt").read_text().splitlines())
assert set(hashes) == {"report.json", "long_tail.py", "replay.py", "shared_prefix.py"}
for name, digest in hashes.items():
    file = (folder if name == "report.json" else here) / name
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest

data = json.loads((folder / "report.json").read_bytes())
model = {"h200": "NVIDIA H200", "b300": "NVIDIA B300 SXM6 AC"}[gpu]
assert data["device"] == model and data["capacity"] == [8,16]
assert [(r["length"], r["shared"]) for r in data["runs"]] == [(4096, False), (4096, True)]
protocol.SESSIONS = 256
traces = [protocol.events_for(4096, shared) for shared in (False, True)]
for a, b in zip(*traces, strict=True):
    assert a[:3] == b[:3] and a[3][16:] == b[3][16:]
for trace, expected in zip(traces, (256, 1)):
    assert len({keys[15] for _, _, turn, _, keys, _ in trace if turn == 1}) == expected


def quantile(ordered, percent):
    return ordered[(len(ordered)*percent + 99)//100 - 1]


latencies = []
print("| Layout | Class | Returns | Sessions | p50 ms | p95 ms | p99 ms |")
print("|---|---|---:|---:|---:|---:|---:|")
for run, trace in zip(data["runs"], traces, strict=True):
    fast, slow = [], []
    groups = {k: [] for k in ("all", "full", "partial", "miss")}
    sessions = [[] for _ in range(256)]
    for row, event in zip(run["rows"], trace, strict=True):
        tick, sid, turn, _, keys, prior = event
        g = h = 0
        for key in keys[:prior]:
            if key in fast:
                g += 1
            elif key in slow:
                h += 1
            else:
                break
        assert (sid, turn, tick, prior, g, h, prior-g-h) == tuple(row[k] for k in
            ("session","turn","tick_ms","prior_blocks","gpu_blocks","host_blocks","recomputed_blocks"))
        assert row["token"] == row["reference_token"] and row["ttft_ns"] > 0
        if turn > 1:
            kind = "full" if g+h == prior else "partial" if g+h else "miss"
            observation = (sid, row["ttft_ns"])
            groups[kind].append(observation)
            groups["all"].append(observation)
            sessions[sid].append(row["ttft_ns"])
        combined = keys + [k for k in fast if k not in keys]
        fast = combined[:8]
        slow = (combined[8:] + [k for k in slow if k not in keys])[:16]
    assert all(len(s) == 4 for s in sessions)
    latencies.append(sessions)
    for kind, group in groups.items():
        values = sorted(ns for _,ns in group)
        ms = [f"{quantile(values,q)/1e6:.3f}" if values else "—" for q in (50,95,99)]
        arm = "shared" if run["shared"] else "private"
        print(f"| {arm} | {kind} | {len(values)} | {len(set(s for s,_ in group))} | " + " | ".join(ms) + " |")

# Keep all four turns together and resample identical session IDs for each arm.
rng = random.Random(73)
improvements = []
for _ in range(2000):
    ids = rng.choices(range(256), k=256)
    tails = [quantile(sorted(ns for sid in ids for ns in arm[sid]), 99) for arm in latencies]
    improvements.append((tails[0]-tails[1])/1e6)
improvements.sort()
print(f"\nPaired session-bootstrap 95% interval for private minus shared overall p99: "
      f"{improvements[49]:.3f} to {improvements[1949]:.3f} ms.")
