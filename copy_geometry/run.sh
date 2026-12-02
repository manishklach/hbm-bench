#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
out=${1:?new evidence directory}
mkdir "$out"
git rev-parse HEAD > "$out/revision.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/device.csv"
nvcc --version > "$out/compiler.txt"
nvcc -arch=sm_90 -O3 -std=c++17 copy_geometry/bench.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o geometry
sha256sum geometry copy_geometry/bench.cu hbm_bench.cu memory_telemetry.h > "$out/build.txt"
cuobjdump --dump-sass geometry | awk '/Function :/{keep=($0 ~ /width_copy/)} keep' > "$out/copy.sass"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 100 > "$out/telemetry.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
shift
./geometry "$@" > "$out/windows.ndjson"
kill "$sampler"; wait "$sampler" || true
trap - EXIT
(cd "$out"; sha256sum -- * > SHA256SUMS)
