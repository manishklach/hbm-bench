"""Run the 4K shared-prefix protocol with 256 sessions at the original 2/4 MiB budget."""
from pathlib import Path
import argparse
import shared_prefix

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    shared_prefix.SESSIONS = 256
    shared_prefix.LENGTHS = (4096,)
    shared_prefix.run(args.report, "cuda")
