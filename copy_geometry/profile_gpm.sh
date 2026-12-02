#!/usr/bin/env bash
set -eu
export PATH=/usr/local/cuda/bin:$PATH
out=profile-data
nvcc -arch=sm_90 -O3 -std=c++17 copy_geometry/bench.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o geometry
for cell in {0..7}; do
 HBM_PROFILE_GPM=1 ./geometry --profile-cell "$cell" > "$out/gpm-$cell.jsonl" 2> "$out/gpm-$cell.csv"
 HBM_PROFILE_GPM=1 HBM_PROFILE_EXTENDED=1 ./geometry --profile-cell "$cell" > "$out/extended-$cell.jsonl" 2> "$out/extended-$cell.csv"
done
git rev-parse HEAD > "$out/gpm-revision.txt"
(cd "$out"; rm -f SHA256SUMS; sha256sum * > SHA256SUMS)
tar czf /tmp/profile.tgz -C "$out" .
