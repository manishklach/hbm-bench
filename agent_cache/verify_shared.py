"""Rebuild cache tiers and last-session provenance outside the timed replay."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from shared_prefix import BLOCK, CAP, LENGTHS, SESSIONS, events_for
from replay import CAPS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", choices=("h200", "b300"), default="h200")
parser.add_argument("--sweep-budget", nargs=2, type=int, metavar=("GPU_BLOCKS", "HOST_BLOCKS"))
args = parser.parse_args()
gpu = args.gpu
model = {"h200": "NVIDIA H200", "b300": "NVIDIA B300 SXM6 AC"}[gpu]
folder = Path(__file__).resolve().parents[1] / "results" / f"shared-prefix-{gpu}"
sources = {"report.json", "replay.py", "shared_prefix.py"}
capacity = CAP
if args.sweep_budget is not None:
    capacity = tuple(args.sweep_budget)
    if capacity not in CAPS or gpu != "h200":
        parser.error("Expected an archived H200 sweep budget in blocks")
    folder = folder.parent / "shared-budget-h200" / f"blocks-{capacity[0]}-{capacity[1]}"
    sources.add("shared_budget_sweep.py")
hashes = dict(line.split()[::-1] for line in (folder / "hashes.txt").read_text().splitlines())
assert set(hashes) == sources
for name, digest in hashes.items():
    path = folder / name if name == "report.json" else Path(__file__).with_name(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
data = json.loads((folder / "report.json").read_bytes())
assert data["device"] == model and data["capacity"] == list(capacity)
assert sorted((r["length"], r["shared"]) for r in data["runs"]) == [
    (n, s) for n in LENGTHS for s in (False, True)]
print("| Phase | Prefix | Layout | Full hits | Any reuse | Cross-session hits | Tokens saved/turn | Cross-session tokens/turn | Median TTFT ms |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
for length in LENGTHS:
    paired = [events_for(length, shared) for shared in (False, True)]
    for left, right in zip(*paired, strict=True):
        assert left[:3] == right[:3] and left[3][length//BLOCK:] == right[3][length//BLOCK:]
    for shared, events in enumerate(paired):
        starts = [e[4][length//BLOCK-1] for e in events if e[2] == 1]
        assert len(set(starts)) == (1 if shared else SESSIONS)
        run, = [r for r in data["runs"] if (r["length"], r["shared"]) == (length, bool(shared))]
        fast, slow, last = [], [], {}
        groups = {"initial": [], "return": []}
        for event, row in zip(events, run["rows"], strict=True):
            tick, sid, turn, blocks, keys, prior = event
            g = h = other = 0
            for key in keys[:prior]:
                if key in fast:
                    g += 1
                elif key in slow:
                    h += 1
                else:
                    break
                other += last[key] != sid
            assert (sid, turn, tick, prior, g, h, prior-g-h) == tuple(row[k] for k in
                ("session","turn","tick_ms","prior_blocks","gpu_blocks","host_blocks","recomputed_blocks"))
            assert row["ttft_ns"] > 0 and row["token"] == row["reference_token"]
            assert shared or other == 0
            groups["initial" if turn == 1 else "return"].append((g+h, prior, other, row["ttft_ns"]/1e6))
            combined = keys + [k for k in fast if k not in keys]
            fast = combined[:capacity[0]]
            slow = (combined[capacity[0]:] + [k for k in slow if k not in keys])[:capacity[1]]
            last.update(dict.fromkeys(keys, sid))
        for phase, records in groups.items():
            n = len(records)
            full = sum(a==b for a,b,_,_ in records)
            any_hit = sum(a>0 for a,_,_,_ in records)
            cross = sum(c>0 for _,_,c,_ in records)
            print(f"| {phase} | {length} | {'shared' if shared else 'private'} | {full}/{n} | {any_hit}/{n} | {cross}/{n} | "
                  f"{mean(a*BLOCK for a,_,_,_ in records):.1f} | {mean(c*BLOCK for _,_,c,_ in records):.1f} | "
                  f"{median(t for *_,t in records):.3f} |")
