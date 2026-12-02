# Fine interleave sweep on H200

A single serial dependent-load chain traverses 128 MiB on one H200. The same 2 MiB-aligned buffer, 32-byte nodes and 4 KiB logical regions serve all conditions. Nine nominal group widths span 8,192 to 16,384 in steps of 1,024. The local control exhausts one region at a time. The random control shuffles all nodes. Each condition runs once in a predetermined nonmonotonic schedule with one warm-up and twelve measured traversals at different starting offsets in the same cycle.

The full 32,768-region footprint is retained at every width. Within each shuffled group, each round visits one node per region. When the nominal width does not divide 32,768, the final group is narrower. The reported average load latency for a traversal includes that group. For example, K=12,288 uses two groups of 12,288 and one of 8,192, while K=16,384 uses two equal groups. The tail column counts regions in the shorter group, or zero for even division. The verifier checks full-cycle crossings, region matches at lag K (including repeated matches in the short group), expected endpoints, all repetitions, sensors and file digests.

Replay with `python pointer_chase/verify.py --interleave-fine`. Acquire a new H200 sweep using `bash pointer_chase/run.sh --interleave-fine` from a checkout without an existing evidence directory. [Raw bundle](evidence/) ? [Earlier coarse sweep](../interleave/)

| Regions | Tail regions | Median ns/load | Repeat range | Above local | Below random |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 242.6 | 242.6-242.6 | 0.0 | 80.4 |
| 8192 | 0 | 261.0 | 256.4-264.5 | 18.4 | 62.0 |
| 9216 | 5120 | 263.0 | 260.5-267.2 | 20.4 | 60.0 |
| 10240 | 2048 | 270.4 | 267.8-274.1 | 27.8 | 52.6 |
| 11264 | 10240 | 275.8 | 273.2-278.8 | 33.2 | 47.2 |
| 12288 | 8192 | 276.2 | 273.3-279.3 | 33.6 | 46.8 |
| 13312 | 6144 | 278.1 | 276.2-282.6 | 35.5 | 44.9 |
| 14336 | 4096 | 283.2 | 281.6-289.7 | 40.7 | 39.7 |
| 15360 | 2048 | 289.7 | 288.1-292.4 | 47.1 | 33.3 |
| 16384 | 0 | 296.2 | 294.8-298.8 | 53.6 | 26.8 |
| random | - | 323.0 | 323.0-323.0 | 80.4 | 0.0 |

The medians rose across all nine nominal widths, gaining 35.2 ns/load between the two equal-group endpoints versus 34.1 in the earlier coarse trial. Several neighboring repeat ranges overlap. The wider groups increase the interval before revisiting a region during full-group rounds, while tail groups dilute that interval. This single placement and permutation cannot establish a TLB capacity or distinguish translation from cache effects. Endpoint sensors read 1,980 MHz SM, 3,201 MHz memory and 27-29 C HBM.
