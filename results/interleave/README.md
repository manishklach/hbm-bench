# Interleaved dependent loads at a fixed 128 MiB footprint

One H200 followed a single dependent chain in a 2 MiB-aligned buffer of 4,194,304 nodes. Every configuration traverses the same 32-byte nodes with the same kernel. For each structured cycle, the host uses the same shuffled order of the 32,768 logical 4 KiB regions and the same permutation of 128 nodes within each region. In groups of K shuffled regions the chain takes one node from each in turn, repeating 128 rounds before advancing to the next group. K=1 exhausts each region locally. K=32,768 visits every region in a round. The separate fully random control shuffles all individual nodes.

K controls reuse distance in the region sequence of a serial chain. It does not change the number of concurrent GPU requests. For every K above one, every link crosses a 4 KiB boundary, so varying K changes region revisit spacing even when the crossing fraction is constant. The verifier checks the expected crossing count and number of matching region indices K positions apart, alongside CPU-checked endpoints, telemetry and the SHA-256 inventory. Each condition had one warm-up and five measured traversals, in a predetermined nonmonotonic condition order on one allocation.

Replay using `python pointer_chase/verify.py --interleave` from the repository root. A fresh H200 acquisition uses `bash pointer_chase/run.sh --interleave` in a checkout without an existing evidence directory. [Raw bundle](evidence/)

Local traversal measured 240.4 ns/load versus 315.8 for random. Medians stayed within 240.3-240.7 through K=256. They rose to 245.4 at 4,096, 259.0 at 8,192, 293.1 at 16,384 and 316.7 at 32,768. Even though every link crosses a region for K>=2, small K retained nearly the full locality benefit. The large-K rise is consistent with sensitivity to translation reuse distance, but cache-sector reuse and memory access order also change. Physical page size, TLB misses and page walks were unobserved. No hardware TLB capacity can be read off this curve. Table entries are in execution order.

| MiB | Pattern | Median ns/load | Min-max ns/load | SM MHz | Memory MHz | HBM C |
|---:|---|---:|---:|---:|---:|---:|
| 128 | 64 | 240.5 | 240.5-240.5 | 1980 | 3201 | 29 |
| 128 | 1 | 240.4 | 240.4-240.5 | 1980 | 3201 | 29 |
| 128 | 4096 | 245.4 | 243.4-246.4 | 1980 | 3201 | 29 |
| 128 | 8 | 240.3 | 240.3-240.3 | 1980 | 3201 | 29 |
| 128 | 32768 | 316.7 | 316.7-316.7 | 1980 | 3201 | 29 |
| 128 | 2 | 240.4 | 240.4-240.4 | 1980 | 3201 | 29 |
| 128 | 256 | 240.7 | 240.6-240.8 | 1980 | 3201 | 29 |
| 128 | random | 315.8 | 315.8-315.9 | 1980 | 3201 | 29 |
| 128 | 16 | 240.5 | 240.5-240.6 | 1980 | 3201 | 29 |
| 128 | 1024 | 241.6 | 241.1-241.8 | 1980 | 3201 | 29 |
| 128 | 4 | 240.4 | 240.4-240.5 | 1980 | 3201 | 29 |
| 128 | 8192 | 259.0 | 256.0-262.3 | 1980 | 3201 | 29 |
| 128 | 32 | 240.4 | 240.4-240.5 | 1980 | 3201 | 29 |
| 128 | 512 | 241.0 | 240.7-241.2 | 1980 | 3201 | 29 |
| 128 | 128 | 240.5 | 240.5-240.6 | 1980 | 3201 | 29-30 |
| 128 | 2048 | 242.8 | 241.9-243.3 | 1980 | 3201 | 30 |
| 128 | 16384 | 293.1 | 290.2-295.3 | 1980 | 3201 | 30 |
