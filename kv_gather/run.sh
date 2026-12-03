#!/usr/bin/env bash
set -euo pipefail
out=${1:?new bundle directory required}
mkdir "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git rev-parse HEAD > "$out/revision.txt"
sha256sum kv_gather/bench.cu kv_gather/PROTOCOL.md > "$out/source.sha256"
nvcc --version > "$out/compiler.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/device.csv"
arch=${KV_GATHER_ARCH:-sm_90}
printf '%s\n' "$arch" > "$out/build-arch.txt"
nvcc -O3 -std=c++17 -arch="$arch" kv_gather/bench.cu -o "$tmp/kv-gather"
"$tmp/kv-gather" --self-test
"$tmp/kv-gather" --benchmark > "$out/windows.ndjson"
(cd "$out"; sha256sum -- * > SHA256SUMS)
python3 kv_gather/verify.py "$out"
