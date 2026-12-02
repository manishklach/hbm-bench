# H200 thermal repeat study

All 352 repeats passed full-array checks. Memory clock read 3,201 MHz at every repeat bracket and every in-window poll. We compared repeats 2–8 of the 1 GiB-per-array, 2,048-launch conditions separately for each pattern: same working set, launch count and observed clocks. These long repeats all had interior polls and a constant observed SM clock of 1,980 MHz.

| Pattern | Median polled HBM temperature across repeats | Median polled GPU temperature across repeats | Effective payload GB/s across repeats |
|---|---:|---:|---:|
| COPY | 44–47 °C | 35–39 °C | 3,865.1–3,867.6 |
| TRIAD | 50–52 °C | 41–43 °C | 4,142.7–4,146.1 |

COPY at 44 °C yielded 3,866.9 GB/s; the two 47 °C repeats yielded 3,865.1 and 3,867.2 GB/s. TRIAD yielded 4,144.7 and 4,145.8 GB/s at 50 °C and 4,144.1 GB/s at 52 °C. Both patterns varied by less than 0.1% across the seven repeats. One warming run with narrow temperature ranges gives no clear evidence of a thermal slowdown. Temperatures and clocks are sampled observations; no clock was locked and temperature was not independently controlled.

![Matched long-window repeats at observed fixed memory clock](temperature.png)

## Coverage and health

All repeats have before/after sensor reads. Of 352 windows, 119 contained at least one complete periodic poll; the other 233 retain their boundary readings and have no interpolated interior temperatures. Across the continuous poll stream the GPU ranged from 27 to 44 °C and device memory from 29 to 52 °C. The allocation exposed a 6,016-bit bus, 150,754,820,096 total framebuffer bytes, 642,842,624 reserved bytes and 60 MiB L2. The memory sensor is device-level. The observations provide no per-stack temperatures.

ECC was enabled. All four health snapshots reported zero corrected and uncorrected device-memory counts (volatile and aggregate), zero remapped rows, no pending remap and no remap failure. All 3,072 reported banks remained in the maximum spare-row-availability bucket. Benchmark repeatability passed again; external agreement still failed the frozen threshold. Absolute results remain experimental effective payload bandwidth.

[Configuration](evidence/memory-config.json) · [First health snapshot](evidence/health-1-before.json) · [Last health snapshot](evidence/health-2-after.json) · [Raw repeats and bracket readings](evidence/repeats.ndjson) · [Interior sensor stream](evidence/sensors.ndjson) · [Replay packet](packet.json) · [On-pod SHA-256 inventory](evidence/SHA256SUMS)

The Runpod H200 in US-NC-1 was created at 20:17:53 UTC on 2026-12-02. The bundle passed replay off-pod before deletion. Deletion returned HTTP 204 and read-back returned 404 by 20:20:21 UTC. Estimated compute for the entire allocation was $0.22 at $5.29/hour.
