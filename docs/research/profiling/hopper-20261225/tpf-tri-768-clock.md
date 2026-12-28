# Triangle multiplication startup cost at 768 tokens

Each [allocation](tpf-tri-768-clock.json) included a private build, then 200 updates on eight H100s. All columns are seconds. The updates are part of the eight-rank step.

| Job | Allocation | Setup and launch | Marker to step | Step | Updates | After step |
|---|---:|---:|---:|---:|---:|---:|
| 9714 | 2509 | 50 | 213 | 2208 | 2065.79 | 38 |
| 9715 | 2478 | 51 | 212 | 2177 | 2033.58 | 38 |

[Training](tpf-tri-768-pair.json) saved +161.58 ms/update after warmup. Measured full allocation throughput changed by +1.25%. Both arms compiled the projections.

The marker-to-step interval includes scheduling and process startup. Subtracting the median of [five earlier controls](stack-build-clock.md) without a private build (0 s) gives estimated additions of 213 and 212 s. The scheduler clock resolves whole seconds.

Charging only the trial for a cold build gives 2296 → 2478 s (-7.34% estimated throughput). At the measured steady rate, recovering 212 s takes about 1,312 updates.

Removing both estimates gives 2296 → 2266 s. A warm launch has a budget of 30 s for extra setup on this run. This estimate holds warmup and teardown fixed. A cached deployment still needs its own timing.
