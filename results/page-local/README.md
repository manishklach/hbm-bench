# Does 4 KiB locality change dependent-load latency?

One H200 ran both orders on the same aligned CUDA buffer at each footprint. The global arm shuffles all 32-byte nodes. The local arm shuffles the aligned 4 KiB regions and independently shuffles the 128 nodes within each region, visiting the entire working set before wrapping. The CPU counts region crossings across the full cycle. The verifier requires exactly one crossing per 128 links for the local arm and more than 99% cross-region links for the global arm.

Both arms use the same single-thread dependent-load kernel and load count. Each has one warm-up and five measured traversals. First-arm order alternates between successive sizes. The table reports CUDA-event nanoseconds per load and bracketing sensor ranges. Sizes ran in ascending order on one placement with one permutation per pattern and size.

The 4 KiB grouping is an experimental address-locality choice. The allocation's GPU page size, TLB hits, page walks and cache hit rates were not observed. Grouping accesses can change translation reuse, cache-sector reuse and memory-controller locality together.

Replay the inventory, geometry, traversal endpoints, sensor status, traversal order and latency summaries with `python pointer_chase/verify.py --page-local`. For a new H200 acquisition run `bash pointer_chase/run.sh --page-local` in a checkout without an existing evidence directory. [Raw bundle](evidence/) ? [Original random sweep](../pointer-chase/)

At 4 and 16 MiB both patterns measured 145.2 ns/load. By 32 MiB page-local ordering saved 11.0 ns/load; at 60 MiB it saved 44.0 ns/load. The local curve still rose below 60 MiB, then leveled at 246.8-246.9 ns/load across 96-192 MiB while random reached 335.6. All measured endpoint readings were 1,980 MHz SM, 3,201 MHz memory and 33 C HBM. Locality changes part of the early rise; these measurements cannot uniquely attribute that part to TLB misses.

| MiB | Pattern | Median ns/load | Min-max ns/load | SM MHz | Memory MHz | HBM C |
|---:|---|---:|---:|---:|---:|---:|
| 4 | random | 145.2 | 145.2-145.2 | 1980 | 3201 | 33 |
| 4 | page-local | 145.2 | 145.2-145.2 | 1980 | 3201 | 33 |
| 16 | page-local | 145.2 | 145.2-145.2 | 1980 | 3201 | 33 |
| 16 | random | 145.2 | 145.2-145.2 | 1980 | 3201 | 33 |
| 32 | random | 179.0 | 178.7-179.7 | 1980 | 3201 | 33 |
| 32 | page-local | 168.0 | 167.7-168.1 | 1980 | 3201 | 33 |
| 48 | page-local | 206.7 | 206.6-206.8 | 1980 | 3201 | 33 |
| 48 | random | 236.5 | 236.4-236.6 | 1980 | 3201 | 33 |
| 56 | random | 247.3 | 247.0-247.6 | 1980 | 3201 | 33 |
| 56 | page-local | 209.6 | 209.4-210.0 | 1980 | 3201 | 33 |
| 60 | page-local | 215.6 | 215.4-216.0 | 1980 | 3201 | 33 |
| 60 | random | 259.6 | 259.5-259.8 | 1980 | 3201 | 33 |
| 64 | random | 274.0 | 273.7-274.4 | 1980 | 3201 | 33 |
| 64 | page-local | 224.2 | 224.0-224.8 | 1980 | 3201 | 33 |
| 72 | page-local | 238.6 | 237.9-239.1 | 1980 | 3201 | 33 |
| 72 | random | 293.2 | 293.2-293.3 | 1980 | 3201 | 33 |
| 96 | random | 316.3 | 316.3-316.4 | 1980 | 3201 | 33 |
| 96 | page-local | 246.8 | 246.8-246.8 | 1980 | 3201 | 33 |
| 128 | page-local | 246.8 | 246.8-246.8 | 1980 | 3201 | 33 |
| 128 | random | 327.1 | 327.1-327.2 | 1980 | 3201 | 33 |
| 192 | random | 335.6 | 335.6-335.6 | 1980 | 3201 | 33 |
| 192 | page-local | 246.9 | 246.9-246.9 | 1980 | 3201 | 33 |
