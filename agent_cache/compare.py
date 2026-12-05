"""Verify matched agent cache traces and print a paired median table."""
import json
from pathlib import Path

from verify import verify

root = Path(__file__).resolve().parents[1] / "results"
folders = [root / "agent-cache-h200", root / "agent-cache-b300"]
summaries = [verify(folder) for folder in folders]
reports = [json.loads((folder / "report.json").read_text()) for folder in folders]
assert [report["hardware"] for report in reports] == ["NVIDIA H200", "NVIDIA B300 SXM6 AC"]
assert reports[0]["torch"] == reports[1]["torch"]
for left, right in zip(reports[0]["runs"], reports[1]["runs"]):
    for h, b in zip(left["rows"], right["rows"]):
        assert {k: v for k, v in h.items() if k not in ("ttft_ns", "token")} == {
            k: v for k, v in b.items() if k not in ("ttft_ns", "token")}
print("| Sessions | GPU / host MiB | Full hits | GPU-ready hits | Prior tokens recomputed | H200 TTFT ms | B300 TTFT ms |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for h, b in zip(*summaries):
    assert h[:-1] == b[:-1]
    n, gpu, host, full, ready, turns, _, missed, latency = h
    print(f"| {n} | {gpu/4:g} / {host/4:g} | {full}/{turns} | {ready}/{turns} | {missed:,} | {latency:.3f} | {b[-1]:.3f} |")
