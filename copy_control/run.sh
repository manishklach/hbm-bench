#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
out=${1:?new evidence directory}
mkdir "$out"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA H200"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.memory --format=csv > "$out/device.csv"
nvcc --version > "$out/compiler.txt"
git clone -q https://github.com/UoB-HPC/BabelStream.git babel
git -C babel checkout -q e01b4a41c98c09c5dfba486efe09cf2e8cd138b8
base=https://raw.githubusercontent.com/NVIDIA/cuda-samples/5f97d7d0dff880bc6567faa4c5e62e389a6d6999
mkdir sample
curl -fsSL "$base/Samples/1_Utilities/bandwidthTest/bandwidthTest.cu" -o sample/bandwidthTest.cu
for h in helper_functions.h helper_image.h helper_cuda.h helper_string.h helper_timer.h exception.h; do
    curl -fsSL "$base/Common/$h" -o "sample/$h"
done
python3 copy_control/adapt.py
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}"
nvcc -O3 -std=c++17 -arch=sm_90 -I. -Xcompiler=-fPIC --shared copy_control/kernels.cu -o libcopycontrol.so
nvcc -O3 -arch=sm_90 copy_control/event_driver.cu -L. -lcopycontrol -o event-driver
cp copy_control/cc_api.h babel/src/
cp copy_control/cc_api.h babel/src/cuda/
cmake -S babel -B babel/build -DMODEL=cuda -DCUDA_ARCH=sm_90 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$PWD -lcopycontrol"
cmake --build babel/build -j4
nvcc -O3 -arch=sm_90 -Isample sample/bandwidthTest.cu -o sample/bandwidthTest
sha256sum event-driver babel/build/cuda-stream libcopycontrol.so sample/bandwidthTest hbm_kernels.inc babel_kernel.inc > "$out/build.txt"
git -C babel diff -- src > "$out/babel.patch"
ldd event-driver | grep libcopycontrol > "$out/event-link.txt"
ldd babel/build/cuda-stream | grep libcopycontrol > "$out/babel-link.txt"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -lms 200 > "$out/telemetry.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
cell=0
for CC_LOOPS in 1 32 100; do
    export CC_LOOPS
    for CC_PATH in vector scalar dtod; do
        export CC_PATH
        drivers=(event babel)
        if (( cell % 2 )); then drivers=(babel event); fi
        for driver in "${drivers[@]}"; do
            log="$out/$driver-$CC_PATH-$CC_LOOPS"
            if [[ $driver == event ]]; then ./event-driver > "$log.stdout" 2> "$log.log"
            else babel/build/cuda-stream --only Copy --float -s 268435456 -n 8 --csv > "$log.stdout" 2> "$log.log"; fi
        done
        cell=$((cell+1))
    done
    for rep in $(seq 1 8); do
        sample/bandwidthTest --dtod --mode=range --start=1073741824 --end=1073741824 --increment=1 \
            > "$out/reference-$CC_LOOPS-$rep.stdout" 2> "$out/reference-$CC_LOOPS-$rep.log"
    done
done
kill "$sampler"; wait "$sampler" || true
trap - EXIT
(cd "$out"; sha256sum -- * > SHA256SUMS)
