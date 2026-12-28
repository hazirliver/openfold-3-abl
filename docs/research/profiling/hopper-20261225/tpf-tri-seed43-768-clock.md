# Triangle multiplication startup cost at 768 tokens · training seed 43

Each [allocation](tpf-tri-seed43-768-clock.json) included a private build, then 200 updates on eight H100s. All columns are seconds. The updates are part of the eight-rank step.

| Job | Allocation | Setup and launch | Marker to step | Step | Updates | After step |
|---|---:|---:|---:|---:|---:|---:|
| 9729 | 2547 | 51 | 213 | 2239 | 2097.95 | 44 |
| 9730 | 2526 | 52 | 214 | 2216 | 2073.22 | 44 |

[Training](tpf-tri-seed43-768-pair.json) saved +118.51 ms/update after warmup. Measured full allocation throughput changed by +0.83%. Both arms compiled the projections.

The marker-to-step interval includes scheduling and process startup. Subtracting the median of [five earlier controls](stack-build-clock.md) on training seed 42 without a private build (0 s) gives estimated additions of 213 and 214 s. The scheduler clock resolves whole seconds.

Charging only the trial for a cold build gives 2334 → 2526 s (-7.60% estimated throughput). At the measured steady rate, recovering 214 s takes about 1,806 updates.

Removing both estimates gives 2334 → 2312 s. A warm launch has a budget of 22 s for extra setup on this run. This estimate holds warmup and teardown fixed. A cached deployment still needs its own timing.
