"""Import and offline-verify a single profiled KV gather v1 launch."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import sys
from pathlib import Path

READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
HITS = "lts__t_sectors_lookup_hit.sum"
MISSES = "lts__t_sectors_lookup_miss.sum"
METRICS = (READ, WRITE, HITS, MISSES)
FIELDS = ("batch", "block", "layout", "format", "rep")
ORDER = list(itertools.product((32, 128), (8, 4096), ("contiguous", "scattered"),
                               ("fp16", "int4"), range(9)))
FILES = ("capture.json", "profile.csv", "application.jsonl", "profiler.log")


def derive(folder):
    blobs = {name: (folder / name).read_bytes() for name in FILES}
    capture = json.loads(blobs["capture.json"])
    cell = tuple(capture[key] for key in FIELDS)
    ordinal = ORDER.index(cell)
    if cell[-1] == 0:
        raise ValueError("Warm-up cannot be a measured launch")
    args = capture["argv"]
    expected = ["ncu", "--replay-mode", "kernel", "--cache-control", capture["cache_control"],
                "--launch-skip", str(ordinal), "--launch-count", "1", "--metrics",
                ",".join(METRICS), "--export", "profile", "./kv-gather", "--benchmark"]
    if args != expected or capture["cache_control"] not in ("all", "none"):
        raise ValueError("Acquisition command does not map to the requested v1 launch")
    result = dict(schema=1, cell=dict(zip(FIELDS, cell)), ordinal=ordinal,
                  acquisition=capture, hashes={k: hashlib.sha256(v).hexdigest() for k,v in blobs.items()},
                  counters={}, dram_bytes_per_row=None, l2_sector_hit_fraction=None)
    log = blobs["profiler.log"].decode()
    if "ERR_NVGPUCTRPERM" in log:
        return dict(result, status="access_denied")
    if capture["exit_code"] != 0 or "==ERROR==" in log:
        raise ValueError("Failed capture without a recognized permission denial")
    samples = [json.loads(line) for line in blobs["application.jsonl"].splitlines() if line.strip()]
    if len(samples) != len(ORDER):
        raise ValueError("Incomplete correctness stream")
    for sample, key in zip(samples, ORDER):
        if (tuple(sample[k] for k in FIELDS) != key or sample["correct"] is not True
                or sample["tokens"] != key[0] * 512):
            raise ValueError("Incorrect or mismapped application sample")
    reader = csv.DictReader(io.StringIO(blobs["profile.csv"].decode("utf-8-sig")))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Missing or duplicate CSV header")
    units, *rows = list(reader)
    if len(rows) != 1:
        raise ValueError("Expected one profiled launch after the units row")
    row = rows[0]
    templ = "true" if cell[3] == "int4" else "false"
    if not re.search(r"\bgather<" + templ + r">\s*\(", row["Kernel Name"]):
        raise ValueError("Wrong gather kernel specialization")
    def dims(label):
        value = row[label].strip().strip("()")
        return tuple(int(v.strip()) for v in value.split(","))
    tokens = cell[0] * 512
    if dims("Grid Size") != (tokens, 1, 1) or dims("Block Size") != (128, 1, 1):
        raise ValueError("Wrong launch geometry")
    for metric in METRICS:
        raw = row.get(metric)
        if raw in (None, "", "n/a", "N/A"):
            result["counters"][metric] = None
            continue
        unit = "byte" if metric in (READ, WRITE) else "sector"
        if units[metric] != unit or not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", raw):
            raise ValueError(f"Invalid base-unit count for {metric}")
        result["counters"][metric] = int(raw.replace(",", ""))
    read, write, hits, misses = (result["counters"][m] for m in METRICS)
    if read is not None and write is not None:
        result["dram_bytes_per_row"] = (read + write) / tokens
    if hits is not None and misses is not None and hits + misses:
        result["l2_sector_hit_fraction"] = hits / (hits + misses)
    return dict(result, status="missing_counters" if None in (read, write, hits, misses) else "measured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("import", "verify"))
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    result = derive(args.bundle)
    path = args.bundle / "counter-report.json"
    if args.action == "import":
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_bytes()) != result:
        raise ValueError("Report differs from acquisition artifacts")
    print(result["status"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Invalid counter bundle: {exc}")
