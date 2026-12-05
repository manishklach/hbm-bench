# KV gather physical-counter import

This offline importer accepts one kernel result exported from NVIDIA Nsight Compute, with raw base-unit metric columns and a units row. It targets the unmodified gather v1 benchmark. The current fixtures are synthetic. The first H200 run must confirm the available metric names, CSV spelling and profiler behavior on that installation. [Protocol extension](../../docs/kv-measurement-extension.md) · [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)

## Bundle

- `capture.json` records the executed argument vector in `argv`, the profiler process exit code in `exit_code`, `cache_control` (all or none), and the five fields `batch`, `block`, `layout`, `format`, `rep`. Use the values from the selected application cell. Preserve the actual argv at acquisition. Record device, profiler version, executable digest and source revision as additional fields.
- `application.jsonl` contains the original 144 correctness rows from that same process, including warm-ups. Keep profiling diagnostics separately in `profiler.log`. Retain the binary profiler report with hardware evidence.
- `profile.csv` is the unedited output of `ncu --import profile.ncu-rep --page raw --csv --print-units base --kernel-name-base demangled`. On a permission denial preserve the failure log and create empty files for absent streams.

The importer requires an unfiltered single-process invocation with exactly one profiled launch. For batch 32, block 8, contiguous FP16, measured repeat 1, the zero-based skip is 1. For the matching INT4 launch it is 10. These ordinals follow the frozen application loop, which includes one warm-up before eight measured launches in every cell. A kernel filter would change the skip semantics.

~~~sh
ncu --replay-mode kernel --cache-control none --launch-skip 1 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_lookup_hit.sum,lts__t_sectors_lookup_miss.sum --export profile ./kv-gather --benchmark
~~~

The verifier checks the command against the cell and the complete application sequence, then checks the profiled specialization and grid/block geometry. Layout and software block size share kernel symbols and geometry. Their identification depends on the original invocation and report being captured together. Profiler-internal replay passes contribute one aggregate row. Duplicate result rows are ambiguous and rejected. Cache-control and replay settings travel with the output. Keep unprofiled event timings separate.

## Import and replay

~~~sh
python kv_gather/counters/counters.py import BUNDLE
python kv_gather/counters/counters.py verify BUNDLE
python -m unittest discover -s kv_gather/counters -v
~~~

Import writes `counter-report.json` with SHA-256 digests of the four inputs. Verify re-derives the entire report. Invalid mappings, failed correctness, malformed counts and unknown failures exit nonzero. A valid record of missing counters or denied access exits successfully with an explicit status; consumers requiring physical measurements must check status and metric availability.

DRAM bytes per gathered KV row counts all kernel reads and writes divided by batch × 512. L2 sector hit fraction uses hits / (hits + misses) with matching whole-L2 counter scopes. An absent component leaves its derived value null. A measured zero remains zero. A zero sector denominator leaves the fraction null. If hardware rejects the metric request outright, retain the diagnostic and capability inventory. An unknown profiler error cannot qualify as a measured launch.
