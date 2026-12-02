#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
result=${1:?supply a fresh output directory}
mkdir "$result"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA H200"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.memory --format=csv > "$result/device.csv"
nvcc --version > "$result/compiler.txt"
nvcc -O3 -std=c++17 -arch=sm_90 hbm_bench.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o hbm-bench
sha256sum hbm-bench hbm_bench.cu memory_telemetry.h > "$result/build.txt"
git clone -q https://github.com/UoB-HPC/BabelStream.git babel
git -C babel checkout -q e01b4a41c98c09c5dfba486efe09cf2e8cd138b8
python3 - <<'PY'
from pathlib import Path
p=Path("babel/src/main.cpp")
s=p.read_text()
needle="timings[i].push_back(dt(bench[i]));"
assert s.count(needle)==1
p.write_text(s.replace(needle,needle+'\n        fprintf(stderr,"RAW %s %zu %.17g\\n",bench[i].label,k+1,timings[i].back());'))
PY
cmake -S babel -B babel/build -DMODEL=cuda -DCUDA_ARCH=sm_90 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_BUILD_TYPE=Release
cmake --build babel/build -j4
exe=$(find babel/build -type f -name '*stream' -executable | head -1)
reference() {
  for mib in 1024 2048; do
    "$exe" --float -s $((mib*262144)) -n 8 --csv > "$result/babel-$1-$mib.csv" 2> "$result/babel-$1-$mib.log"
  done
}
reference before
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu --format=csv -lms 100 > "$result/telemetry.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
HBM_TELEMETRY_DIR="$result" ./hbm-bench > "$result/repeats.ndjson"
kill "$sampler"; wait "$sampler" || true
trap - EXIT
reference after
base=https://raw.githubusercontent.com/NVIDIA/cuda-samples/5f97d7d0dff880bc6567faa4c5e62e389a6d6999
mkdir -p sample
curl -fsSL "$base/Samples/1_Utilities/bandwidthTest/bandwidthTest.cu" -o sample/bandwidthTest.cu
for header in helper_functions.h helper_image.h helper_cuda.h helper_string.h helper_timer.h exception.h; do
  curl -fsSL "$base/Common/$header" -o "sample/$header"
done
# CUDA 13 removed cudaDeviceProp.computeMode. Check device selection directly.
sed -i 's/deviceProp.computeMode == cudaComputeModeProhibited/cudaSetDevice(currentDevice) != cudaSuccess/' sample/bandwidthTest.cu
nvcc -O3 -arch=sm_90 -Isample sample/bandwidthTest.cu -o sample/bandwidthTest
for rep in $(seq 1 8); do
  sample/bandwidthTest --dtod --mode=range --start=1073741824 --end=1073741824 --increment=1 > "$result/bandwidth-$rep.txt"
done
(cd "$result"; sha256sum -- * > SHA256SUMS)
