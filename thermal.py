"""Verify thermal telemetry, align sensor reads and stratify matched repeats."""
import json
from pathlib import Path
import sys
from collections import defaultdict
from statistics import median

from verify import packet, require


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def value(record,key):
    field=record[key]
    require(isinstance(field["status"],int),key)
    require((field["value"] is None) == (field["status"] != 0),key)
    return field["value"]


def thermal(folder):
    base=packet(folder)
    config=read(folder/"memory-config.json")
    require(config["model"]==base["device"]["model"] and
            config["l2_bytes"]==base["device"]["l2_bytes"],"configuration identity")
    for key in ("nvml_total_bytes","reserved_bytes","bus_bits","max_mem_mhz"):
        value(config,key)
    samples=records(folder/"sensors.ndjson")
    require(all(a["read_end_us"] <= b["read_start_us"] for a,b in zip(samples,samples[1:])),
            "sensor ordering")
    groups=defaultdict(list)
    summary=[]
    health={}
    previous=0
    for r in records(folder/"repeats.ndjson")[1:]:
        s=r["sweep"]
        if s not in health:
            health[s]=[read(folder/f"health-{s}-{phase}.json") for phase in ("before","after")]
            for snap in health[s]:
                for k in snap:
                    if k!="mono_us":
                        value(snap,k)
        a,b=r["start_us"],r["end_us"]
        require(previous <= r["before"]["read_start_us"] and r["before"]["read_end_us"]<=a<b
                <=r["after"]["read_start_us"],"repeat chronology")
        require(health[s][0]["mono_us"]<=a and b<=health[s][1]["mono_us"],"health chronology")
        require(r["before"]["read_start_us"] <= r["before"]["read_end_us"] and
                r["after"]["read_start_us"] <= r["after"]["read_end_us"], "sensor boundaries")
        previous=r["after"]["read_end_us"]
        inside=[v for v in samples if a<=v["read_start_us"]<=v["read_end_us"]<=b]
        obs=[r["before"],*inside,r["after"]]
        values={k:[value(v,k) for v in obs] for k in ("gpu_c","hbm_c","mem_mhz","sm_mhz")}
        clocks=set(values["mem_mhz"])
        fixed=next(iter(clocks)) if len(clocks)==1 and None not in clocks else None
        rate=(2 if r["pattern"]=="COPY" else 3)*(r["array_mib"]<<20)*r["launches"]/(1e6*r["event_ms"])
        # Count driver-timestamped HBM sensor readings once, even when polling returns cached data.
        distinct={v["hbm_driver_timestamp_us"]:value(v,"hbm_c") for v in inside
                  if v["hbm_driver_timestamp_us"]>0 and value(v,"hbm_c") is not None}
        temps=[value(v,"hbm_c") for v in inside if value(v,"hbm_c") is not None]
        temp=median(temps) if temps else None
        gpu=[value(v,"gpu_c") for v in inside if value(v,"gpu_c") is not None]
        sm=[v for v in values["sm_mhz"] if v is not None]
        summary.append(dict(sweep=s,pattern=r["pattern"],array_mib=r["array_mib"],launches=r["launches"],
            repeat=r["repeat"],polls_inside=len(inside),distinct_hbm_driver_timestamps=len(distinct),
            fixed_mem_mhz=fixed,median_polled_hbm_c=temp,
            median_polled_gpu_c=median(gpu) if gpu else None,
            sm_clock_range_mhz=[min(sm),max(sm)] if sm else None,effective_gbs=rate))
        if fixed and temp is not None and r["repeat"]>1 and r["array_mib"]==1024:
            groups[r["pattern"],r["launches"],fixed,temp].append(rate)
    strata=[dict(pattern=p,launches=n,mem_mhz=c,hbm_c=t,repeats=len(v),median_gbs=median(v))
            for (p,n,c,t),v in sorted(groups.items())]
    return dict(inventory_sha256=base["inventory_sha256"],config=config,health=health,
                repeats=summary,temperature_strata=strata)


if __name__=="__main__":
    print(json.dumps(thermal(Path(sys.argv[1])),indent=2,allow_nan=False))
