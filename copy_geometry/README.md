# Scalar versus float4 COPY on one H200

Cross 4-byte FP32 and 16-byte float4 in the same templated grid-stride loop with two **fixed launch dimensions**: (4 × SM count) blocks of 256 threads and ceil(number of FP32 elements / 1024) blocks of 1024 threads. The large grid remains identical for float4; three quarters of its threads have no element to copy. This measures the interaction with the actual prior launch dimensions. Block size and grid size vary together.

One source and one destination array, each 1 GiB; CUDA-event timing, one synchronization per window, 1/32/100 copies, eight repeats, median of repeats 2–8, plus range and repeat 1. Use the same seeded input and full-array known-answer checker as HBM Bench. Rotate the four cells through the run order each repeat. Preserve compiler output and machine-code disassembly to check emitted access width. No change to the frozen external reference gate.

For the full block-count × thread-count follow-up, run `bash copy_geometry/run.sh evidence --cross-blocks`. This design uses the Cartesian product of 528 and 262,144 blocks, 256 and 1,024 threads, 4- and 16-byte accesses, and 1/32/100 copies. Rotate eight conditions per repeat and retain the original timing and correctness protocol.
