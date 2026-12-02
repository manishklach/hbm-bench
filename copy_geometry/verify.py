"""Verify the crossed COPY study and regenerate the 12 median/range summaries."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(folder):
    required = {"revision.txt","build.txt","telemetry.csv","device.csv","compiler.txt",
                "copy.sass","windows.ndjson"}
    inventory = {}
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        check(name in required and name not in inventory, "manifest filename")
        inventory[name] = digest
    check(set(inventory)==required and {p.name for p in folder.iterdir()}==required|{"SHA256SUMS"},
          "incomplete or extra evidence")
    for name, digest in inventory.items():
        check(hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name)
    sections = (folder/"copy.sass").read_text().split("Function :")[1:]
    check(len(sections)==2,"expected two compiled COPY kernels")
    check(sum("float4" in v.splitlines()[0] for v in sections)==1,"scalar and float4 required")
    for section in sections:
        vector = "float4" in section.splitlines()[0]
        for op in ("LDG","STG"):
            instructions = re.findall(r"\b"+op+r"(?:\.[A-Z0-9_]+)*\b",section)
            check(instructions and all((".128" in ins)==vector for ins in instructions),
                  f"unexpected width for {op}")
    device, *rows = [json.loads(s) for s in (folder/"windows.ndjson").read_bytes().splitlines()]
    check(device["model"]=="NVIDIA H200" and device["array_bytes"]==2**30,"device or array")
    sizes = device["sm_count"]*4,2**18
    groups = defaultdict(list)
    expected_order=[(count,rep,slot) for count in (1,32,100) for rep in range(9) for slot in range(4)]
    check([(r["copies"],r["repeat"],r["slot"]) for r in rows]==expected_order,"execution order")
    for row in rows:
        i=len(groups[row["copies"],row["threads"],row["width"]])
        k=(row["slot"]+i)%4
        check(row["repeat"]==i and 0<=row["slot"]<4 and row["correct"] is True,"repeat or output")
        check(row["threads"]==(1024 if k>=2 else 256) and row["width"]==(16 if k%2 else 4)
              and row["blocks"]==sizes[k//2],"grid, width or order")
        ms=row["event_ms"]
        check(math.isfinite(ms) and ms>0,"time")
        groups[row["copies"],row["threads"],row["width"]].append(2*device["array_bytes"]*row["copies"]/(ms*1e6))
    check(set(groups)=={(n,t,w) for n in (1,32,100) for t in (256,1024) for w in (4,16)},"coverage")
    summary=[]
    for (n,t,w),rates in sorted(groups.items()):
        check(len(rates)==9,"warm-up plus eight repeats required")
        summary.append(dict(copies=n,blocks=sizes[1 if t==1024 else 0],threads=t,width_bytes=w,
                            repeat1_gbs=rates[1],median_gbs=median(rates[2:]),
                            range_gbs=[min(rates[2:]),max(rates[2:])]))
    return summary


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
