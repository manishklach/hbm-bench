"""Sweep retained tier capacities using the frozen shared-prefix runner."""
import hashlib
from pathlib import Path
import sys

from replay import CAPS
import shared_prefix

if __name__ == "__main__":
    root = Path(sys.argv[1])
    for gpu, host in CAPS:
        folder = root / f"blocks-{gpu}-{host}"
        folder.mkdir(parents=True, exist_ok=False)
        shared_prefix.CAP = (gpu, host)
        report = folder / "report.json"
        shared_prefix.run(report, "cuda")
        files = [report] + [Path(__file__).with_name(name) for name in
                            ("replay.py", "shared_prefix.py", "shared_budget_sweep.py")]
        (folder / "hashes.txt").write_text("".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files))
        print(folder, flush=True)
