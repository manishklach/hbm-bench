"""Verify a KV gather v1 bundle and summarize CUDA-event measurements."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

def require(ok, message):
    if not ok:
        raise ValueError(message)

def summarize(rows):
    result = []
    conditions = itertools.product((32, 128), (8, 4096), ("contiguous", "scattered"), ("fp16", "int4"))
    require(len(rows) == 144, "expected 16 warm-ups and 128 timed rows")
    for i, (batch, block, layout, fmt) in enumerate(conditions):
        cell = rows[9*i:9*i+9]
        times = []
        tokens = batch * 512
        for rep, row in enumerate(cell):
            require((row["batch"], row["block"], row["layout"], row["format"], row["rep"]) ==
                    (batch, block, layout, fmt, rep), "unexpected cell or repeat")
            require(row["correct"] is True and row["tokens"] == tokens, "correctness or token count")
            ms = row["ms"]
            require(type(ms) in (float, int) and math.isfinite(ms) and ms > 0, "invalid event time")
            if rep:
                times.append(ms * 1e6 / tokens)
        ns = median(times)
        payload = 512 if fmt == "fp16" else 128
        scales = 0 if fmt == "fp16" else 4
        result.append(dict(batch=batch, block_tokens=block, layout=layout, format=fmt,
                           median_ns_per_token=ns, range_ns_per_token=[min(times),max(times)],
                           payload_bytes_per_token=payload, scale_bytes_per_token=scales,
                           index_bytes_per_token=8, output_bytes_per_token=512,
                           payload_GB_s=payload/ns, logical_total_GB_s=(payload+scales+8+512)/ns))
    return result

def verify(folder):
    names = {"windows.ndjson", "device.csv", "compiler.txt", "revision.txt", "source.sha256"}
    if (folder/"build-arch.txt").exists():
        names.add("build-arch.txt")
    require({p.name for p in folder.iterdir()} == names | {"SHA256SUMS"}, "bundle inventory")
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name in names, "duplicate or unknown manifest entry")
        names.remove(name)
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest, name)
    require(not names, "missing digest")
    return summarize([json.loads(s) for s in (folder/"windows.ndjson").read_bytes().splitlines()])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    print(json.dumps(verify(parser.parse_args().bundle), indent=2))
