# Combined attention and multiplication startup at 768 tokens · training seed 43

The installed control ran first on eight H100s. The [rows](tpf-dual-seed43-768-clock.json) follow submission order. All times are seconds. Build time falls within the marker-to-step interval. Updates are part of the eight-rank step. Slurm and the UTC markers resolve whole seconds.

| Job | Allocation | Setup and launch | Marker to step | Build | Step | 200 updates | After step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9836 | 2344 | 50 | 0 | 0.00 | 2250 | 2103.67 | 44 |
| 9837 | 2809 | 52 | 522 | 521.06 | 2191 | 2048.75 | 44 |

**Measured.** [Updates 221–400](tpf-dual-seed43-768-pair.json) took 10.08808 → 9.80805 s/update (+2.86% throughput, +280.03 ms saved per update). Including all 200 updates throughput changed by +2.68%. Only the trial paid the measured 521.06 s private build. Full allocation time was 2344 → 2809 s (-16.55% throughput).

**Estimate.** Removing only the timed build from the trial gives 2344 → 2287.94 s (+2.45% throughput). This holds other startup, imports, warmup and teardown fixed and assumes zero cache retrieval cost. A warm job remains unmeasured.

At the measured steady rate, the build alone costs about 1,861 updates of savings. Starting from the actual 200-update allocation gap and holding other costs fixed, estimated break-even is near 1,861 total updates.
