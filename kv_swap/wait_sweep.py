"""Replay the frozen 32K benchmark at eight tool waits on a single GPU."""
import argparse
import json
import random
from pathlib import Path
from statistics import median

import bench

WAITS_MS = [0, 40, 65, 75, 79, 85, 100, 125]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    waits = WAITS_MS.copy()
    random.Random(31).shuffle(waits)
    if args.action == "run":
        args.directory.mkdir(parents=True, exist_ok=True)
        for wait in waits:
            bench.WAIT = wait / 1000
            bench.run(args.directory / f"wait-{wait}.json")
    print("wait_ms | resident / demand / prefetch TTFT ms | demand / prefetch GB/s")
    for wait in WAITS_MS:
        bench.WAIT = wait / 1000
        data = json.loads((args.directory / f"wait-{wait}.json").read_text())
        bench.verify(data)
        assert data["expected_token"] == 2648 and data["gpu"] == "NVIDIA H200"
        latency, bandwidth = [], []
        for mode in bench.MODES:
            rows = [r for r in data["rows"] if r["mode"] == mode]
            latency.append(median((r["token_ns"] - r["ready_ns"]) / 1e6 for r in rows))
            if mode != "resident":
                bandwidth.append(median(data["bytes"] / (r["restore_ms"] * 1e6) for r in rows))
        print("RESULT", wait, *(f"{x:.3f}" for x in latency + bandwidth))


if __name__ == "__main__":
    main()
