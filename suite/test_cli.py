"""Exercise the public CLI with the compiled CPU engine. No GPU or network required."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

cli = Path(__file__).resolve().parents[1] / "hbm.py"
engine = Path(sys.argv[1]).resolve()

def call(*args, success=True):
    process = subprocess.run([sys.executable, str(cli), *map(str,args)], capture_output=True, text=True)
    if (process.returncode == 0) != success:
        raise RuntimeError(f"{args}: {process.stdout} {process.stderr}")
    return process.stdout

with TemporaryDirectory() as tmp:
    report = Path(tmp) / "baseline.json"
    opts = ["--backend","cpu","--engine",engine,"--sizes","1,2","--repeats","2"]
    call("run",*opts,"--output",report)
    call("verify",report)
    table = call("compare",report,report)
    assert table.count("1.000x")==14
    call("run",*opts,"--output",report,success=False)
    call("run",*opts,"--tests","h2d",success=False)
    doc = json.loads(report.read_text())
    doc["cells"][0]["samples"].pop()
    invalid = Path(tmp) / "invalid.json"
    invalid.write_text(json.dumps(doc))
    call("verify",invalid,success=False)
