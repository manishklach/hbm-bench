# Pinned KV restore and resumed time to first token

This benchmark measures the time from a simulated tool result becoming available to the first greedy token reaching the host. A seeded 32-layer decoder prefills 32,768 token IDs. Eight heads of width 128 per layer produce a contiguous 4 GiB FP16 key/value tensor. A fixed one-token tool result resumes the same prefix each time. The decoder uses random weights, eager PyTorch and CUDA Flash Attention. Its per-layer decode includes appending the new key/value via concatenation. Absolute TTFT is specific to this implementation.

The benchmark snapshots KV to pinned host RAM once outside timing. Resident trials retain the device cache. Swapped trials overwrite the destination before the wait and restore the full snapshot in one asynchronous copy. On-demand restore starts after the 250 ms tool wait. Prefetch starts at the beginning of that wait. Both insert a stream dependency before decode. A separate device reference enables bitwise verification after every trial. This tests movement into a reusable device buffer under no competing traffic or memory pressure.

All six permutations of the three conditions run once in seeded order after a resident warm-up. Host monotonic timestamps measure TTFT and CUDA events measure restore time. Restore GB/s uses decimal bytes per second. Recorded samples include submission, tool-ready and token-ready timestamps. The workload excludes eviction time, serving queues, tokenization and networking.

~~~sh
python kv_swap/bench.py run report.json
python kv_swap/bench.py verify report.json
~~~

Verification needs only Python. Run acquisition with PyTorch 2.8+, a CUDA Flash Attention capable GPU and at least 4 GiB of available pinned host memory.

## Shorter tool waits

Run the same 4 GiB snapshot protocol at 0, 40, 65, 75, 79, 85, 100 and 125 ms with the commands below. One process rebuilds the seeded decoder and prefix per wait. Waits run in seeded shuffled order, with six permutations of the three conditions at each wait. Raw host timestamps preserve the actual tool-ready interval, including timer overshoot. At zero nominal wait, prefetch submission itself precedes the ready timestamp.

~~~sh
python kv_swap/wait_sweep.py run results/kv-wait-h200
python kv_swap/wait_sweep.py verify results/kv-wait-h200
~~~

[H200 sweep measurements](../results/kv-wait-h200/)
