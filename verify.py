"""Verify an H200 pilot archive and regenerate its per-device JSON packet."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median, stdev


def require(ok, why):
    if not ok:
        raise ValueError(why)


def packet(folder):
    inventory = {}
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name == Path(name).name and name not in inventory, "invalid inventory")
        inventory[name] = digest
    require(set(inventory) == {p.name for p in folder.iterdir() if p.name != "SHA256SUMS"},
            "incomplete inventory")
    for name, digest in inventory.items():
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest, name)
    device, *rows = [json.loads(line) for line in (folder/"repeats.ndjson").read_text().splitlines()]
    require(device["model"]=="NVIDIA H200" and device["l2_bytes"]>0, "device")
    groups = defaultdict(list)
    for r in rows:
        require(r["correct"] is True and 0 < r["event_ms"] < math.inf and r["wall_ms"]>0,
                "correctness or timing failure")
        v = r["gpm_dram_pct"]
        require(v is None or 0 <= v <= 100, "GPM range")
        groups[r["sweep"],r["pattern"],r["array_mib"],r["launches"]].append(r)
    expected = {(s,p,2**e,32) for s in (1,2) for p in ("COPY","TRIAD") for e in range(3,13)}
    expected.update((1,p,1024,n) for p in ("COPY","TRIAD") for n in (256,2048))
    require(groups.keys()==expected, "sweep coverage")
    conditions = []
    speeds = {}
    for (s,p,m,n), reps in sorted(groups.items()):
        require([r["repeat"] for r in reps]==list(range(1,9)), "repeat sequence")
        payload = (2 if p=="COPY" else 3)*(m<<20)*n
        rates = [payload/(r["event_ms"]*1e6) for r in reps]
        steady = rates[1:]
        speeds[s,p,m,n] = median(steady)
        values = [r["gpm_dram_pct"] for r in reps[1:] if r["gpm_dram_pct"] is not None]
        conditions.append(dict(sweep=s,pattern=p,array_mib=m,launches=n,
            repeat1_gbs=rates[0], median_gbs=median(steady), range_gbs=[min(steady),max(steady)],
            cv_pct=100*stdev(steady)/mean(steady), median_window_ms=median(r["event_ms"] for r in reps[1:]),
            gpm_valid=len(values), median_gpm_pct=median(values) if values else None))
    g1 = [c for c in conditions if c["pattern"]=="TRIAD" and c["array_mib"]==1024 and c["launches"]==32]
    drift = abs(g1[1]["median_gbs"]/g1[0]["median_gbs"]-1)*100
    references = []
    for m in (1024,2048):
        for side in ("before","after"):
            raw = (folder/f"babel-{side}-{m}.log").read_text()
            for p in ("COPY","TRIAD"):
                matches=re.findall(rf"^RAW {p.title()} (\d+) ([\d.eE+-]+)$",raw,re.M)
                require([int(k) for k,_ in matches]==list(range(1,9)), "reference repeats")
                rate=median((2 if p=="COPY" else 3)*(m<<20)/float(t)/1e9 for _,t in matches[1:])
                references.append(dict(reference="BabelStream",side=side,pattern=p,array_mib=m,
                    gbs=rate, difference_pct=100*(speeds[1,p,m,32]/rate-1)))
    rates=[]
    for rep in range(1,9):
        log=(folder/f"bandwidth-{rep}.txt").read_text()
        match=re.search(r"^\s*1073741824\s+([0-9.]+)",log,re.M)
        require(match and "PASS" in log,"bandwidthTest")
        rates.append(float(match[1]))
    rate=median(rates[1:])
    references.append(dict(reference="bandwidthTest",pattern="COPY",array_mib=1024,
        gbs=rate,difference_pct=100*(speeds[1,"COPY",1024,32]/rate-1)))
    return dict(device=device,protocol="H200 COPY/TRIAD pilot 1",inventory_sha256=
        hashlib.sha256((folder/"SHA256SUMS").read_bytes()).hexdigest(),conditions=conditions,
        g1_drift_pct=drift,g1_pass=drift<=3 and all(c["cv_pct"]<=3 for c in g1),
        reference_comparisons=references,
        g2="failed" if any(abs(v["difference_pct"])>5 for v in references) else "incomplete",
        missing_reference="2 GiB exceeds bandwidthTest signed CLI range",g3="untested")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    args=parser.parse_args()
    print(json.dumps(packet(args.bundle),indent=2,allow_nan=False))
