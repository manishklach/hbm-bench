# B300 SXM6 AC full suite compared with H200

One Runpod B300 SXM6 AC in US-WA-2 ran the same source (c5004b7), CUDA 13.0.88 compiler, driver 595.112.07 and suite settings as the archived H200 in US-NC-1. Release builds targeted sm_103 and sm_90 respectively. Each cell includes one checked warm-up and five measured repeats. All 180 B300 sample records passed verification on the pod and after download. The downloaded JSON SHA-256 and engine digest matched the acquisition record.

[B300 JSON](report.json) · [Hashes](hashes.txt) · [Device](device.csv) · [Compiler](compiler.txt) · [Source revision](revision.txt) · [H200 JSON](../suite-h200/report.json) · [Workload definitions](../../docs/suite.md)

## Median per workload and size

Sizes are per array. Rates are decimal GB/s. Kernel COPY counts bytes read and written. Transfer rates count payload once. Lower ns/load indicates a faster dependent pointer chase.

| Workload | Unit | 4 MiB H200 / B300 | 64 MiB H200 / B300 | 256 MiB H200 / B300 |
|---|---|---:|---:|---:|
| read | GB/s | 645.67 / 564.97 | 1,211.53 / 2,641.25 | 1,347.57 / 1,323.96 |
| write | GB/s | 572.37 / 455.11 | 3,426.72 / 4,378.19 | 4,072.14 / 5,607.36 |
| copy | GB/s | 1,159.93 / 903.94 | 1,885.08 / 2,113.00 | 2,060.83 / 2,270.87 |
| triad | GB/s | 1,591.97 / 1,370.09 | 2,382.22 / 2,620.35 | 2,585.09 / 2,945.09 |
| stride32 | GB/s | 647.27 / 637.82 | 577.81 / 1,272.54 | 450.04 / 538.15 |
| gather | GB/s | 954.41 / 1,117.09 | 713.48 / 1,478.26 | 503.95 / 722.33 |
| chase | ns/load | 142.63 / 150.10 | 250.03 / 173.63 | 331.25 / 336.67 |
| h2d | GB/s | 50.78 / 44.90 | 54.86 / 54.67 | 55.21 / 55.51 |
| d2h | GB/s | 39.11 / 37.32 | 53.97 / 55.62 | 54.97 / 56.71 |
| d2d | GB/s | 582.54 / 579.96 | 1,837.99 / 2,637.93 | 2,044.51 / 3,014.23 |

At 64 MiB, the B300 chase took 31% less time per load. At 256 MiB the two placements were within 2% on chase, while B300 gather and device-to-device transfer rates were 43% and 47% higher. Host transfers clustered around 55–57 GB/s at 256 MiB. These are measurements of one allocation per GPU, and host transfer rates include the host path.

## Replay

~~~sh
python hbm.py verify results/suite-b300/report.json
python hbm.py compare results/suite-h200/report.json results/suite-b300/report.json
~~~
