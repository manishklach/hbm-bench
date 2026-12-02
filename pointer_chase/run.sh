#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
mkdir evidence
git rev-parse HEAD > evidence/revision.txt
nvcc --version > evidence/compiler.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > evidence/device.csv
nvcc -O3 -std=c++17 -arch=sm_90 pointer_chase/bench.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o chase
cuobjdump --dump-sass chase > evidence/chase.sass
./chase "$@" > evidence/windows.ndjson
(cd evidence; sha256sum * > SHA256SUMS)
tar czf /tmp/chase.tgz -C evidence .
