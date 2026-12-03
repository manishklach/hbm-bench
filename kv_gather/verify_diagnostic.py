"""Verify the balanced diagnostic archive and report measured-window medians."""
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
folder = root / "results/kv-diagnostic/evidence"
required = {"compiler.txt","build.txt","revision.txt","device.csv","windows.ndjson"}
assert {p.name for p in folder.iterdir()} == required | {"SHA256SUMS"}
for line in (folder/"SHA256SUMS").read_text().splitlines():
    digest,name = line.split()
    required.remove(name)
    assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest
assert not required and "B300 SXM6 AC" in (folder/"device.csv").read_text()
rows = iter(map(json.loads,(folder/"windows.ndjson").read_bytes().splitlines()))
readings = defaultdict(list)
last = 0
def consume(**expected):
    global last
    r = next(rows)
    assert all(r[k]==v for k,v in expected.items())
    assert r["correct"] is True and math.isfinite(r["ms"]) and r["ms"]>0
    for side in ("before","after"):
        sensors = r[side]["sensors"]
        assert last <= sensors["read_start_us"] <= sensors["read_end_us"]
        last = sensors["read_end_us"]
        for field in ("sm_mhz","mem_mhz","gpu_c","hbm_c","power_mw"):
            v = r[side]["power_mw"] if field=="power_mw" else sensors[field]
            assert v["status"]==0 and v["value"]>0, (field,v)
            if r["rep"]:
                readings[field].append(v["value"])
    return r["ms"]

def copy(phase):
    rates = defaultdict(list)
    for rep,n in product(range(5),(1,32)):
        ms=consume(op="copy",phase=phase,rep=rep,n=n,bytes_one_way=256*2**20)
        if rep: rates[n].append(2*256*2**20*n/(ms*1e6))
    print("COPY",phase,"GB/s (1, 32):",*(round(median(rates[n]),1) for n in (1,32)))

copy("before")
print("| Batch | Block | Layout | Single FP16 / INT4 | Grouped FP16 / INT4 | Speedup single / grouped |")
print("|---:|---:|---|---:|---:|---:|")
position = defaultdict(list)
for batch,block,scatter in product((32,128),(8,4096),(0,1)):
    t=defaultdict(list)
    for rep,w,pos in product(range(9),range(2),range(2)):
        n=(1,256)[(rep//2+w)%2]
        fmt=("fp16","int4")[(rep+pos)%2]
        ms=consume(op="gather",batch=batch,block=block,scatter=scatter,rep=rep,n=n,pos=pos,format=fmt)
        if rep:
            ns=ms*1e6/(n*batch*512)
            t[n,fmt].append(ns)
            t[n,fmt,pos].append(ns)
    for n,fmt in product((1,256),("fp16","int4")):
        position[n].append(median(t[n,fmt,1])/median(t[n,fmt,0]))
    a,b,c,d=[median(t[n,fmt]) for n,fmt in product((1,256),("fp16","int4"))]
    print(f"| {batch} | {block} | {('contiguous','scattered')[scatter]} | {a:.3f} / {b:.3f} | {c:.3f} / {d:.3f} | {a/b:.3f} / {c/d:.3f} |")
copy("after")
assert next(rows,None) is None
for n,ratios in position.items():
    print("Second/first position ratio across matched cells, median and range",n,*(round(x,3) for x in (median(ratios),min(ratios),max(ratios))))
for field,v in readings.items():
    print(field,min(v),max(v))
