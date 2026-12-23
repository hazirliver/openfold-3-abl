# GPU activity and HBM utilization

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The 768-token cuEq trace leaves less GPU idle time than 384. At 768, the selected attention backward kernel reaches just 3.8% of sustained peak HBM throughput, while a forward gated multiplication launch reaches 75.8%.

![Activity by capture](../figures/utilization.svg)

## What fraction of each trace did we examine?

| Trace | GPU busy | NCCL alone | Non-NCCL work s | Compatible | Unmatched |
|---|---:|---:|---:|---:|---:|
| [S01](../results/S01.md) cuEq 384 | 41.0% | 1.8% | 14.37 | 38.5% | 61.5% |
| [S02](../results/S02.md) Native 384 | 63.2% | 0.1% | 24.38 | 47.4% | 52.6% |
| [S03](../results/S03.md) Triton 384 | 51.3% | 0.1% | 18.86 | 38.6% | 61.4% |
| [S04](../results/S04.md) cuEq 640 | 77.2% | 8.5% | 36.46 | 47.8% | 52.2% |
| [S05](../results/S05.md) cuEq 768 | 82.6% | 3.3% | 53.93 | 50.8% | 49.2% |
| [S06](../results/S06.md) cuEq 384 | 45.3% | 0.1% | 10.73 | 40.6% | 59.4% |
| [S07](../results/S07.md) cuEq 384 | 55.1% | 16.3% | 13.50 | 41.0% | 59.0% |

GPU busy uses the interval union of kernels, CUDA copies and memsets on the traced device divided by the elapsed EMA-to-EMA window. It includes collective waiting. S01–S05 cover rank 0 at 233–237. S06 covers rank 0 at 320–323. S07 covers rank 1 at 233–237. The runs were separate. A shorter idle interval can mean a slower kernel, more communication or less time waiting for data. It is not a measure of achieved FLOP/s.

Non-NCCL work adds clipped kernel durations and excludes explicit copies and memsets. Compatible means an exact demangled symbol hash and all six grid and block dimensions also occurred in an isolated replay of that path. The denominator is kernel work in seconds. This is an **upper bound on comparable work**. The same launch can see different strides, values, cache conditions or dependencies. HBM counters were measured only on isolated calls, so no fraction of the live distributed run has direct per-kernel HBM counters.

## Compute and memory signals

The following table picks the longest ordinary isolated launch inside each attention direction. The selected kernel need not be the same operation across paths. The full per-launch CSV also covers multiplication and normalization.

| Replay | Launch | µs | SM % | Tensor % | HBM % | Occupancy % | Signal |
|---|---|---:|---:|---:|---:|---:|---|
| [N01](../results/N01.md) cuEq 384 | forward #6 | 375.1 | 48.7 | 12.0 | 12.1 | 18.4 | Unresolved |
| [N01](../results/N01.md) cuEq 384 | backward #19 | 1,682.9 | 28.0 | 8.2 | 6.6 | 12.5 | Unresolved |
| [N02](../results/N02.md) cuEq 768 | forward #6 | 2,846.4 | 47.4 | 12.6 | 6.6 | 18.6 | Unresolved |
| [N02](../results/N02.md) cuEq 768 | backward #19 | 12,724.0 | 27.5 | 8.5 | 3.8 | 12.5 | Unresolved |
| [N06](../results/N06.md) cuEq 640 | forward #6 | 1,624.6 | 48.3 | 12.6 | 8.0 | 18.6 | Unresolved |
| [N06](../results/N06.md) cuEq 640 | backward #19 | 7,355.9 | 27.7 | 8.4 | 4.3 | 12.5 | Unresolved |
| [N07](../results/N07.md) Native 384 | forward #4 | 769.8 | 63.0 | 5.3 | 35.0 | 93.5 | Unresolved |
| [N07](../results/N07.md) Native 384 | backward #12 | 451.4 | 30.6 | 0.2 | 89.9 | 49.9 | High HBM |
| [N08](../results/N08.md) Triton 384 | forward #3 | 1,206.5 | 19.4 | 2.4 | 3.7 | 36.9 | Unresolved |
| [N08](../results/N08.md) Triton 384 | backward #10 | 1,083.6 | 19.3 | 4.3 | 8.1 | 12.5 | Unresolved |

SM is throughput as a percentage of sustained peak, tensor is active tensor-pipeline cycles relative to sustained peak and HBM is DRAM throughput relative to sustained peak. Occupancy describes resident warps. These are different denominators. HBM throughput is independent of the number of GiB allocated. No HBM percentage is inferred from memory footprint, GPU busy or byte counts alone.

The CSV flags readings of at least 70% as high to screen for further tests. A flag cannot prove a bottleneck. High SM throughput can reflect instructions other than tensor operations. Low SM and HBM can reflect dependency chains, limited occupancy, cache traffic or launch latency. For the low-occupancy attention backward kernel, compare equal-work scheduling variants at fixed precision, tracking eligible warps, register use, occupancy and ordinary latency. For high-HBM multiplication, test reduced traffic at unchanged arithmetic and compare both bytes and time. Require a reduction on the critical path before claiming recovered training time.

[All launch counters](../exports/counters.csv) · [Coverage](../exports/utilization.json) · [Replay study](ncu.md) · [Timeline methodology](nsys.md) · [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

Run `python3 scripts/openbind/profiling/coverage_sql.py "$RANK_DIR"` on the worker for each SQLite window. Rebuild with `python3 scripts/openbind/profiling/utilization.py`. Each saved coverage row contains the symbol hash, six dimensions, launch count and summed nanoseconds.
