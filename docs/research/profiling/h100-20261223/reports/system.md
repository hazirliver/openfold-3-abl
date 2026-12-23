# CUDA submissions, dependencies and device samples

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The gradient buffer contained 1,473,175,152 bytes per rank on update 236. Rank 0 spent more than six seconds without CUDA submissions before it could use that buffer.

![Largest submission gaps](../figures/launch.svg)

| Trace | Step | Launch gap | GPU gap | HtoD | DtoD | DtoH | NCCL alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| S01 | 236 | 6,340.8 | 6,340.9 | 13.7 | 75.4 | 19.5 | 10.9 |
| S01 | 237 | 322.9 | 322.9 | 2.7 | 60.2 | 18.9 | 7.5 |
| S07 | 236 | 5,532.4 | 159.8 | 10.2 | 60.6 | 19.0 | 5,540.8 |
| S04 | 236 | 344.0 | 344.0 | 22.7 | 157.7 | 23.2 | 7.8 |
| S05 | 236 | 181.9 | 159.5 | 26.9 | 215.6 | 26.3 | 10.0 |
| S06 | 322 | 81.2 | 81.2 | 11.3 | 60.0 | 18.8 | 11.3 |

All values are ms. Gaps are maxima. Each copy column is the interval union for that direction. The final column excludes overlap with all other recorded work. The two gaps can coincide, and the columns cannot be added. S07 is rank 1 in a separate run. The rest trace rank 0. See [Nsight Systems](nsys.md) for timing disturbance.

## What crossed the reduction boundary?

Rank 0’s [T01](../results/T01.md) Chrome metadata contains a broadcast of one 64-bit integer, then three barrier and all-reduce pairs on an eight-rank group. The reductions carried 1 and 4,147 signed 64-bit integers (8 and 33,176 bytes) and 368,293,788 FP32 values (1,473,175,152 bytes). The order agrees with the three [M01 reduction ranges](communication.md). The metadata gives logical input sizes. NCCL can use multiple kernels or combine work, and barrier metadata reports zero elements. Actual packets, link bandwidth and sequence numbers on peers remain unknown. T01's export delayed the next step, so its timing is excluded.

## Which streams depended on each other?

Each of the 34 traced updates issued 4,408 runtime stream waits. Joining event records to synchronization activity on process, device, context, event and event synchronization ID yielded the same pattern on all 29 rank 0 updates.

| Event source → waiting stream | Waits per update |
|---|---:|
| Most kernels → auxiliary kernel stream | 4,393 |
| Auxiliary → most kernels | 1 |
| Most kernels → stream without kernels | 7 |
| Stream without kernels → most kernels | 7 |

The primary stream carries the most kernel launches. Event ordering alone cannot establish how long a dependent kernel waited. Records with both event IDs set to the unsigned 32-bit maximum were excluded. Their counts match stream synchronization API calls, including 8,426 at S01 update 236. The S07 synchronization rows reported device 0 while events and kernels reported device 1. We kept these 22,040 waits unresolved under the strict join. Source and target streams may have additional dependencies outside the capture.

## Activity samples across diagnostics

Rank 0 sampled visible devices every two seconds from process launch, including startup and export. Each row averages valid device observations across the whole diagnostic. GPU % is the NVIDIA sampled utilization reading. These numbers have different boundaries from the Nsight union. Memory clock and used GiB cannot establish HBM throughput. The constant configured power ceiling was 700 W. Sparse samples cannot exclude transient throttling or other contention. The early passes and clean controls lack these continuous samples.

| ID | GPUs | Samples | GPU % | SM MHz | Memory MHz | °C | W | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K01 | 8 | 1,680 | 53.3 | 1897 | 2619 | 46.0 | 232.3 | 17.9 |
| K02 | 8 | 2,808 | 76.0 | 1936 | 2619 | 46.5 | 400.5 | 41.6 |
| K03 | 8 | 1,704 | 54.7 | 1898 | 2619 | 48.3 | 241.7 | 18.1 |
| K04 | 8 | 1,712 | 53.9 | 1899 | 2619 | 47.5 | 238.7 | 18.0 |
| K05 | 8 | 2,840 | 75.4 | 1933 | 2619 | 54.8 | 416.1 | 41.5 |
| K06 | 8 | 2,232 | 68.4 | 1924 | 2619 | 43.7 | 358.4 | 31.8 |
| K07 | 8 | 1,800 | 63.8 | 1905 | 2619 | 48.3 | 318.1 | 19.3 |
| K08 | 8 | 1,776 | 55.2 | 1901 | 2619 | 36.5 | 244.2 | 18.1 |
| L01 | 8 | 2,808 | 77.6 | 1931 | 2619 | 56.3 | 417.9 | 41.8 |
| L02 | 8 | 1,712 | 54.7 | 1899 | 2619 | 48.5 | 234.9 | 18.2 |
| L03 | 8 | 2,928 | 75.6 | 1934 | 2619 | 55.8 | 412.4 | 42.2 |
| L04 | 8 | 2,344 | 68.8 | 1923 | 2619 | 53.8 | 363.1 | 32.0 |
| P01 | 8 | 1,736 | 53.8 | 1901 | 2619 | 47.9 | 239.1 | 17.9 |
| R01 | 8 | 1,664 | 55.0 | 1901 | 2619 | 35.6 | 226.7 | 18.2 |
| R02 | 8 | 1,840 | 43.2 | 1909 | 2619 | 35.0 | 219.0 | 18.7 |
| S02 | 8 | 2,104 | 66.0 | 1921 | 2619 | 50.3 | 289.3 | 19.9 |
| S03 | 8 | 2,016 | 60.5 | 1915 | 2619 | 46.3 | 238.2 | 19.2 |
| S04 | 8 | 2,584 | 70.8 | 1936 | 2619 | 41.8 | 322.7 | 32.8 |
| S05 | 8 | 3,128 | 75.4 | 1944 | 2619 | 54.8 | 381.5 | 42.8 |
| S06 | 8 | 4,344 | 67.7 | 1953 | 2619 | 47.9 | 251.7 | 22.7 |
| S07 | 8 | 1,976 | 57.9 | 1922 | 2619 | 34.9 | 210.6 | 18.9 |

[Measurements](../exports/context.json) · [Event matches](../exports/events.jsonl) · [Utilization and HBM](utilization.md) · [PyTorch shapes and stacks](../results/T02.md)

The original worker used the private `context_stats.py` helper. With the archived campaign directory, extract stream dependencies using `python3 scripts/openbind/analysis/edges.py "$C"`. Rebuild with `python3 scripts/openbind/reports/context_report.py`.
