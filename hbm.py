"""HBM Bench CLI. Python standard library only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OPS = {"read": 1, "write": 1, "copy": 2, "triad": 3, "stride32": 2, "gather": 3, "chase": 0}
CORE = tuple(OPS)
TRANSFERS = ("h2d","d2h","d2d")
OPS.update(dict.fromkeys(TRANSFERS, 1))
SCHEMA = "hbm-suite/1"


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["schema"] != SCHEMA:
        raise ValueError("unsupported report schema")
    options = report["options"]
    backend = report["hardware"]["backend"]
    if backend != options["backend"] or backend not in ("cpu", "cuda"):
        raise ValueError("inconsistent backend")
    sizes, ops, repeats = options["sizes"], options["tests"], options["repeats"]
    if (not sizes or not ops or len(set(sizes)) != len(sizes) or len(set(ops)) != len(ops)
            or not all(type(s) is int and 1 <= s <= 1024 for s in sizes)
            or not all(op in OPS for op in ops) or not 1 <= repeats <= 100):
        raise ValueError("invalid report configuration")
    keys = [(s, op) for s in sizes for op in ops]
    if backend == "cpu" and any(op in TRANSFERS for op in ops):
        raise ValueError("transfer tests require CUDA")
    if keys != [(c["mib"], c["op"]) for c in report["cells"]]:
        raise ValueError("missing or unexpected condition")
    for cell in report["cells"]:
        check_samples(cell, repeats)
    return report


def check_samples(cell, repeats):
    size, op, rows = cell["mib"], cell["op"], cell["samples"]
    units = size * 2**20 * OPS[op] if op != "chase" else min(size * 262144 - 1, 262143)
    if len(rows) != repeats + 1:
        raise ValueError("incomplete repeat set")
    for rep, row in enumerate(rows):
        if (row["op"] != op or row["rep"] != rep or row["correct"] is not True
                or row["units"] != units or not math.isfinite(row["ns"]) or row["ns"] <= 0):
            raise ValueError(f"invalid {op} sample at repeat {rep}")


def rates(cell):
    if cell["op"] == "chase":
        return [r["ns"]/r["units"] for r in cell["samples"][1:]]
    return [r["units"]/r["ns"] for r in cell["samples"][1:]]


def display(report):
    print(f"{report['hardware']['device']}  |  {report['hardware']['backend']}  |  {report['options']['repeats']} measured repeats")
    print("    MiB  workload       median          min          max  unit")
    for cell in report["cells"]:
        v = rates(cell)
        unit = "ns/load" if cell["op"] == "chase" else "GB/s"
        print(f"{cell['mib']:7}  {cell['op']:<8} {median(v):11.3f} {min(v):12.3f} {max(v):12.3f}  {unit}")


def run(args):
    sizes = [int(s) for s in args.sizes.split(",")]
    ops = args.tests.split(",")
    if (not all(1 <= s <= 1024 for s in sizes) or len(set(sizes)) != len(sizes)
            or not all(op in OPS for op in ops) or len(set(ops)) != len(ops)
            or not 1 <= args.repeats <= 100 or args.device < 0):
        raise ValueError("choose unique sizes 1-1024 MiB, known workloads, and 1-100 repeats")
    if args.backend == "cpu" and any(op in TRANSFERS for op in ops):
        raise ValueError("transfer tests require CUDA")
    if args.output and args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    name = "hbm-" + args.backend + (".exe" if os.name == "nt" else "")
    candidates = [ROOT / "build" / "Release" / name, ROOT / "build" / name]
    engine = args.engine or next((p for p in candidates if p.is_file()), None)
    if not engine or not engine.is_file():
        raise ValueError(f"build {name} first (see docs/suite.md), or pass --engine PATH")
    report = dict(schema=SCHEMA, host=platform.platform(), processor=platform.processor(),
                  engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
                  options=dict(sizes=sizes, tests=ops, repeats=args.repeats, device=args.device,
                               backend=args.backend), cells=[])
    for size in sizes:
        for op in ops:
            result = subprocess.run([str(engine.resolve()), str(args.device), str(size), str(args.repeats), op],
                                    capture_output=True, text=True)
            if result.returncode:
                raise ValueError(f"{op} at {size} MiB failed: {result.stderr.strip()}")
            hardware, *samples = map(json.loads, result.stdout.splitlines())
            if hardware["backend"] != args.backend or report.setdefault("hardware",hardware) != hardware:
                raise ValueError("engine/backend or hardware mismatch")
            cell = dict(mib=size, op=op, samples=samples)
            check_samples(cell, args.repeats)
            report["cells"].append(cell)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    display(report)


def main():
    parser = argparse.ArgumentParser(description="HBM Bench memory measurement suite")
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("list", help="list workloads")
    p = cmd.add_parser("run", help="measure and validate a device")
    p.add_argument("--backend", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--sizes", default="4,64,256", help="comma-separated MiB per array")
    p.add_argument("--tests", default=",".join(CORE), help="comma-separated workloads")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, help="save raw samples to a new JSON file")
    p.add_argument("--engine", type=Path, help="explicit native executable")
    cmd.add_parser("verify", help="validate and summarize a report").add_argument("report", type=Path)
    c = cmd.add_parser("compare", help="compare matching cells in two reports")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        print("read, write, copy, triad, stride32, gather: effective decimal GB/s\nchase: dependent-load ns/load\nh2d, d2h, d2d: CUDA transfer payload GB/s (opt-in)")
    elif args.command == "run":
        run(args)
    elif args.command == "verify":
        display(read_report(args.report))
    else:
        a,b = read_report(args.baseline),read_report(args.candidate)
        for key in ("backend","repeats"):
            if a["options"][key] != b["options"][key]:
                raise ValueError(f"comparison requires matching {key}")
        lookup = {(c["mib"],c["op"]): c for c in b["cells"]}
        if set(lookup) != {(c["mib"],c["op"]) for c in a["cells"]}:
            raise ValueError("comparison requires matching workload and size sets")
        print("MiB  workload  baseline  candidate  speedup (>1 is faster)")
        for c in a["cells"]:
            x,y = median(rates(c)),median(rates(lookup[c["mib"],c["op"]]))
            speedup = x/y if c["op"] == "chase" else y/x
            print(f"{c['mib']:4} {c['op']:8} {x:9.3f} {y:10.3f} {speedup:8.3f}x")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"hbm-bench: {error}")
