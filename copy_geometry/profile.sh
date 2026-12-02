#!/usr/bin/env bash
set -eu
export PATH=/usr/local/cuda/bin:$PATH
out=profile-data
mkdir "$out"
nvcc -arch=sm_90 -O3 -std=c++17 copy_geometry/bench.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -o geometry
ncu=$(command -v ncu || find /opt /usr/local -name ncu -type f | head -1)
"$ncu" --version > "$out/version.txt"
metrics=sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum
for stall in long_scoreboard short_scoreboard lg_throttle mio_throttle not_selected wait barrier no_instruction math_pipe_throttle; do
 metrics+=,smsp__average_warps_issue_stalled_${stall}_per_issue_active.ratio
done
for cell in {0..7}; do
 ./geometry --profile-cell "$cell" > "$out/baseline-$cell.jsonl"
 if [[ ! -f "$out/denied.txt" ]]; then
  "$ncu" --csv --page raw --cache-control none --clock-control none --kernel-name regex:width_copy --launch-skip 32 --launch-count 32 --metrics "$metrics" --log-file "$out/ncu-$cell.csv" ./geometry --profile-cell "$cell" > "$out/profile-$cell.log" 2>&1 || true
  if grep -q ERR_NVGPUCTRPERM "$out/ncu-$cell.csv" "$out/profile-$cell.log"; then echo ERR_NVGPUCTRPERM > "$out/denied.txt"; fi
 fi
done
(cd "$out"; sha256sum * > SHA256SUMS)
tar czf /tmp/profile.tgz -C "$out" .
