#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
mkdir evidence
git rev-parse HEAD > evidence/revision.txt
nvcc --version > evidence/compiler.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > evidence/device.csv
nvcc -O3 -std=c++17 -arch=sm_103 kv_gather/diagnostic.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o diagnostic
sha256sum diagnostic kv_gather/{bench,diagnostic}.cu memory_telemetry.h > evidence/build.txt
./diagnostic > evidence/windows.ndjson
(cd evidence; sha256sum * > SHA256SUMS)
tar czf /tmp/diag.tgz -C evidence .
