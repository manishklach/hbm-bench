# One H200, two timers, three COPY paths

In our thermal pilot, three programs reported 2,231, 3,866 and 4,269 GB/s for a one-GiB copy. Before treating any one as an HBM ceiling, we needed to know how much of the difference came from running a different kernel and how much came from starting and stopping a different clock. On a fresh H200, we made both timing drivers call the same compiled code. [Original thermal comparison](h200-at-fixed-clock.md#why-a-repeatable-number-can-fail-validation)

![HBM Bench and BabelStream timers across scalar, vector and device-to-device copy paths at 1, 32 and 100 copies, with bandwidthTest on the device-to-device path](../../results/copy-control/throughput.png)

Each panel holds the number of copies per synchronization fixed. Each marker is the median of repeats 2–8; whiskers span those seven observations. Both drivers linked one shared library, used the same indexed FP32 input, and checked the entire output after each window. The HBM Bench driver recorded CUDA events around the launch loop. BabelStream used its host clock around the COPY dispatch and final synchronization. Effective throughput counts one GiB read plus one GiB written per copy.

## Switch the timer, then switch the kernel

At 32 copies, the scalar kernel delivered 2,184.3 GB/s under CUDA events and 2,185.1 GB/s under BabelStream's timer. For the vector kernel the corresponding numbers were 3,828.2 and 3,835.5. Switching clocks and drivers moved either kernel's median by less than 0.2%. Switching kernel **within** either driver raised throughput by about 75%. The separation also held in the one-copy and 100-copy windows.

The implementations differ in two ways at once. HBM Bench uses 16-byte vectors, 256 threads per block and four blocks per SM. The BabelStream CUDA kernel uses scalar FP32, 1,024 threads per block and a grid covering the array. The experiment identifies the combined effect. Isolating access width from grid geometry would require varying each independently. [Frozen protocol and harness adaptation](../../copy_control/)

## Why bandwidthTest was faster

NVIDIA's sample calls CUDA device-to-device copy. We therefore ran that API through each driver too. At the sample's native 100-copy window, HBM Bench events around the API yielded **4,244.7 GB/s**, the BabelStream host timer yielded **4,229.3 GB/s**, and bandwidthTest yielded **4,244.8 GB/s**. In the same window the vector kernel delivered 3,830.2 GB/s under CUDA events. Matching the API and window reproduced the sample rate; matching only the timer left a roughly 9.8% gap.

The one-copy sample was noisier: its seven retained runs ranged from 3,611.1 to 4,205.1 GB/s. At 100 copies the range narrowed to 4,243.4–4,245.3 GB/s. Those are independent sample invocations with the sample's own allocation and input initialization. The comparison establishes effective payload throughput on one H200 at this array size. It does not measure physical DRAM transactions or retroactively pass the pilot's 5% agreement gate. [Verified raw bundle](../../results/copy-control/evidence/) · [All medians and ranges](../../results/copy-control/packet.json) · [Replay instructions](../matched-copy.md)

The follow-up on one H200 crosses scalar and float4 with both exact launch grids. At 32 copies the width gain was 80.5% on the compact grid and 34.1% on the larger grid. [Width-by-grid experiment and graphs](width-and-grid.md)
