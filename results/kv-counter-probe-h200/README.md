# H200 KV gather counter-access probe

One Runpod H200 in US-NC-1 ran the frozen gather benchmark. Nsight Compute selected measured repeat 1 of batch 32, contiguous layout, 8-token blocks, FP16. It connected to the process and returned ERR_NVGPUCTRPERM. The measurement therefore stops at the access gate. Physical DRAM read bytes, write bytes and L2 sector hit fraction are unavailable on this placement. The separate INT4 profiler capture was skipped.

The application emitted all 144 expected correctness records, including warm-ups. The five acquisition files matched the on-pod SHA-256 manifest after download, and the frozen verifier reproduced access_denied. The benchmark continuing through its cells establishes output correctness only. Its CUDA-event times cannot supply physical byte counts.

[Profiler diagnostic](fp16/profiler.log) · [Verified counter report](fp16/counter-report.json) · [Command and device metadata](fp16/capture.json) · [SHA-256 manifest](SHA256SUMS)

~~~sh
python kv_gather/counters/counters.py verify results/kv-counter-probe-h200/fp16
~~~
