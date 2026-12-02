"""Replay every matched COPY window from a verified experiment archive."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root):
    inventory={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(name==Path(name).name and name not in inventory, "inventory name")
        inventory[name]=digest
    require(set(inventory)=={p.name for p in root.iterdir() if p.name!="SHA256SUMS"}, "inventory coverage")
    for name,digest in inventory.items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name)
    require("NVIDIA H200" in (root/"device.csv").read_text(),"device")
    links=[(root/f"{k}-link.txt").read_text().split("=>")[1].split()[0] for k in ("babel","event")]
    require(links[0]==links[1] and links[0].endswith("/libcopycontrol.so"),"shared kernel library")
    rows=[]
    def add(driver,path,count,ms):
        require(len(ms)==8 and all(0<t<1e5 for t in ms),"timing windows")
        rates=[2*(1<<30)*count/(t*1e6) for t in ms]
        rows.append(dict(driver=driver,path=path,count=count,repeat1_gbs=rates[0],
                         median_gbs=median(rates[1:]),range_gbs=[min(rates[1:]),max(rates[1:])]))
    for count in (1,32,100):
        for path in ("scalar","vector","dtod"):
            for driver in ("event","babel"):
                raw=(root/f"{driver}-{path}-{count}.log").read_text().splitlines()
                ms=[]
                for line in raw:
                    if not line.startswith("MATCH "):
                        require(not re.search("error|failed",line,re.I),"unexpected diagnostic")
                        continue
                    marker,k,n,rep,size,t=line.split()
                    require((k,int(n),int(rep),int(size))==(path,count,len(ms)+1,1<<30),"repeat or payload")
                    ms.append(float(t))
                add(driver,path,count,ms)
        ms=[]
        for rep in range(1,9):
            prefix=root/f"reference-{count}-{rep}"
            marker,size,n,t=prefix.with_suffix(".log").read_text().strip().split()
            require((marker,int(size),int(n))==("CHECK",1<<30,count),"reference payload")
            raw=prefix.with_suffix(".stdout").read_text()
            rate=re.search(r"^\s*1073741824\s+([\d.]+)",raw,re.M)
            require("Result = PASS" in raw and rate and
                    abs(float(rate[1])-2*(1<<30)*count/(float(t)*1e6))<0.1,"reference bandwidth")
            ms.append(float(t))
        add("bandwidthTest","dtod",count,ms)
    return rows


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
