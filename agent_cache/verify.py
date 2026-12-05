"""Independently replay both tier lists, verify outcomes, and tabulate raw timings."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from replay import BLOCK, BLOCK_BYTES, CAPS, trace


def verify(folder):
    report = folder / "report.json"
    for digest, name in (line.split() for line in (folder / "hashes.txt").read_text().splitlines()):
        path = report if name == "report.json" else Path(__file__).with_name(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    data = json.loads(report.read_text())
    assert data["block_bytes"] == BLOCK_BYTES and len(data["runs"]) == 12
    summaries = []
    for sessions in (4, 12):
        reference = {}
        for cap in CAPS:
            run, = [r for r in data["runs"] if (r["sessions"], r["gpu_capacity_blocks"],
                     r["host_capacity_blocks"]) == (sessions, *cap)]
            fast, slow = [], []
            rows = iter(run["rows"])
            for tick, sid, turn, _, keys, prior in trace(sessions):
                g = h = 0
                for key in keys[:prior]:
                    if key in fast:
                        g += 1
                    elif key in slow:
                        h += 1
                    else:
                        break
                if turn:
                    r = next(rows)
                    assert (r["tick_ms"], r["session"], r["turn"], r["prior_blocks"],
                            r["gpu_blocks"], r["host_blocks"], r["recomputed_blocks"]) == (
                            tick, sid, turn, prior, g, h, prior-g-h)
                    assert r["ttft_ns"] > 0
                    assert reference.setdefault((sid, turn), r["token"]) == r["token"]
                combined = [*keys, *(k for k in fast if k not in keys)]
                fast = combined[:cap[0]]
                slow = (combined[cap[0]:] + [k for k in slow if k not in keys])[:cap[1]]
            assert next(rows, None) is None
            records = run["rows"]
            misses = sum(r["recomputed_blocks"] for r in records)
            total = sum(r["prior_blocks"] for r in records)
            summaries.append((sessions, *cap, sum(r["recomputed_blocks"] == 0 for r in records),
                              sum(r["gpu_blocks"] == r["prior_blocks"] for r in records),
                              len(records), 100*(1-misses/total), misses*BLOCK,
                              median(r["ttft_ns"] for r in records)/1e6))
    return summaries


if __name__ == "__main__":
    for row in verify(Path(sys.argv[1])):
        print("%d sessions, %d/%d blocks: %d full, %d GPU, %d turns, %.2f%% tokens reused, %d recomputed, %.3f ms" % row)
