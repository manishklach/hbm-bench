# B300 SXM6 AC KV gather counter probe

One Runpod B300 SXM6 AC in US-WA-2 ran the same gather source and FP16 probe as the H200, compiled for sm_103. The target was measured repeat 1, batch 32, contiguous layout and 8-token blocks (16,384 gathered KV rows). Nsight Compute connected, then reported ERR_NVGPUCTRPERM. The access gate therefore skipped the separate INT4 capture. Physical DRAM read/write bytes per gathered row and L2 sector hit rate remain unavailable for this placement.

The application emitted all 144 ordered correctness samples. After download, all five files matched the on-pod SHA-256 manifest, the source digest matched the benchmark, and the importer reproduced access_denied. The H200 and B300 probes both encountered the same permission error.

[Raw diagnostic](fp16/profiler.log) · [Verified report](fp16/counter-report.json) · [Capture metadata](fp16/capture.json) · [Acquisition hashes](SHA256SUMS) · [H200 probe](../kv-counter-probe-h200/)

~~~sh
python kv_gather/counters/counters.py verify results/kv-counter-probe-b300/fp16
~~~
