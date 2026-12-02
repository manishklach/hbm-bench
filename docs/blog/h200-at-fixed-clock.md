# Does a warmer H200 lose memory bandwidth at the same clock?

The first COPY repeat in our comparison reached 3,866.9 GB/s at a median HBM temperature of 44 °C. By the time the memory reached 47 °C, two repeats at that temperature delivered 3,865.1 and 3,867.2 GB/s. Those last two observations bracket the cooler reading. On this H200, warming by three degrees produced no consistent COPY slowdown.

![Two scatter plots of COPY and TRIAD effective bandwidth against median HBM temperature. Labels identify repeats 2 through 8.](h200-hbm-temperature.png)

Each dot is a full repeat with 1 GiB **per array**, 2,048 kernel launches and a successful full-array output check. We use the median of memory-temperature polls whose entire read fell inside that repeat. The memory clock read 3,201 MHz at the boundaries and in every interior poll; the observed SM clock was 1,980 MHz. Clock locking and temperature control were outside the experiment. The panels have separate, zoomed vertical scales to make the small within-pattern variation visible. [Raw repeats](../../results/thermal/evidence/repeats.ndjson) · [Timestamped sensor reads](../../results/thermal/evidence/sensors.ndjson)

TRIAD ran later with two input arrays and one output. Its seven repeats spanned 4,142.7–4,146.1 GB/s as median HBM temperature rose from 50 to 52 °C. The spread was below 0.1% for both patterns. Comparing the hotter TRIAD points directly with the cooler COPY points would mix temperature, run order and kernel differences. The evidence supports a narrow finding about repeatability within those temperature bands on one device. It leaves the behavior near a thermal limit open.

## Why a repeatable number can fail validation

COPY counts one array read plus one write. TRIAD counts two reads plus a write. Dividing those payload bytes by CUDA-event elapsed seconds gives the effective GB/s on the vertical axis. The 60 MiB L2 cache is much smaller than the 2 GiB COPY and 3 GiB TRIAD working sets. Even so, payload accounting alone cannot tell us how many bytes crossed the physical HBM interface.

The external comparison uses a separate **32-launch window** from this same thermal acquisition. Repeats 2–8 supply the median at 1 GiB per array. The TRIAD medians in two HBM Bench sweeps agreed within 0.031%, yet every available external comparison exceeded the preregistered 5% tolerance.

| Pattern | HBM Bench | BabelStream before / after | NVIDIA bandwidthTest |
|---|---:|---:|---:|
| COPY | 3,866.0 GB/s | 2,231.2 / 2,235.7 GB/s | 4,269.0 GB/s |
| TRIAD | 4,144.7 GB/s | 2,947.7 / 2,950.7 GB/s | — |

BabelStream used its own CUDA kernels and timed individual operations. HBM Bench used vectorized grid-stride kernels and timed a window of launches. NVIDIA's sample used device-to-device copy calls. Matching array sizes and byte conventions makes the disagreement meaningful; it still leaves the kernel implementation, copy path and timing window as possible causes. BabelStream's before/after medians moved little compared with the gap. COPY also fell **9.44% below** the NVIDIA sample, so the tool was faster than one reference and slower than the other. A matched-kernel, matched-window experiment would separate those effects. The external-agreement gate remains failed. [Reference timings and verified bundle](../../results/thermal/evidence/) · [Benchmark harness](../../pilot.sh)

## What the temperature sensor could see

Only 119 of 352 timed windows contained a complete periodic sensor read. All repeats have boundary readings, and all 14 plotted repeats have interior observations. We left the other windows' interior temperatures unfilled. HBM temperature is a device-level reading; repeated polls can return cached values. Four health snapshots showed zero reported device-memory ECC errors and zero remapped rows. Those snapshots describe the observed sweeps and cannot establish long-term health. [Verified packet](../../results/thermal/packet.json) · [Replay guide](../thermal-replay.md)

A follow-up crossed both harnesses with the same compiled kernels at 1, 32 and 100 copies per window. It isolates the large discrepancy to the kernel implementation and its launch geometry on this H200. [Matched COPY study and graphs](one-h200-two-timers.md)
