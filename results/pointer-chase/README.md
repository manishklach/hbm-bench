# Randomized dependent-load latency on one Runpod H200

A single CUDA thread follows a seeded, shuffled cycle with one 4-byte index per aligned 32-byte node. Each global load uses the preceding index and requests L2 caching with PTX ld.global.cg. The working set below denotes the node-array footprint. Each repeat follows N-1 links from a known point and checks the final index against the permutation on the CPU. CUDA events bracket the entire kernel. Dividing elapsed nanoseconds by loads includes loop, address-generation and amortized launch overhead.

Each size had one warm-up and five measured traversals. SM clock, memory clock and HBM temperature ranges cover the NVML snapshots immediately before and after measured windows. These endpoint observations do not show within-window excursions.

| MiB | Median ns/load | Min-max ns/load | SM MHz | Memory MHz | HBM C |
|---:|---:|---:|---:|---:|---:|
| 4 | 145.4 | 145.4-145.4 | 1980 | 3201 | 29 |
| 16 | 145.4 | 145.4-145.4 | 1980 | 3201 | 29 |
| 32 | 177.2 | 177.1-177.8 | 1980 | 3201 | 29 |
| 48 | 231.6 | 231.5-231.7 | 1980 | 3201 | 29 |
| 56 | 242.3 | 241.9-242.5 | 1980 | 3201 | 29 |
| 60 | 253.0 | 252.9-253.4 | 1980 | 3201 | 29 |
| 64 | 266.4 | 266.3-266.6 | 1980 | 3201 | 29 |
| 72 | 284.4 | 284.3-284.5 | 1980 | 3201 | 29 |
| 96 | 305.7 | 305.6-305.7 | 1980 | 3201 | 29 |
| 128 | 315.8 | 315.8-315.9 | 1980 | 3201 | 29-30 |
| 192 | 323.7 | 323.7-323.7 | 1980 | 3201 | 30 |

Latency increased across the nominal 60 MiB L2 boundary and was already rising at 32 MiB. The shape describes this access pattern on one allocation. Cache hit rate, TLB misses and DRAM command timing were not collected, so the sweep cannot assign individual changes to those mechanisms.

Replay with Python 3 from the repository root using `python pointer_chase/verify.py`. For a fresh H200 acquisition, run `bash pointer_chase/run.sh` from a checkout with no existing evidence directory. [Raw bundle](evidence/) includes the manifest, device and compiler identity, source revision, machine instructions and all bracketed measurements.
