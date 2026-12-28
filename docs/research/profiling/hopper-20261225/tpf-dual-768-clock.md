# Combined attention and multiplication startup at 768 tokens

The trial ran first on eight H100s. The [rows](tpf-dual-768-clock.json) show the installed control first for comparison. All times are seconds. Build time falls within the marker-to-step interval. Updates are part of the eight-rank step. Slurm and the UTC markers resolve whole seconds.

| Job | Allocation | Setup and launch | Marker to step | Build | Step | 200 updates | After step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9812 | 2299 | 52 | 0 | 0.00 | 2210 | 2063.47 | 37 |
| 9811 | 2772 | 54 | 519 | 517.85 | 2162 | 2019.78 | 37 |

**Measured.** [Updates 221–400](tpf-dual-768-pair.json) took 9.92851 → 9.70903 s/update (+2.26% throughput, +219.48 ms saved per update). Including all 200 updates throughput changed by +2.16%. Only the trial paid the measured 517.85 s private build. Full allocation time was 2299 → 2772 s (-17.06% throughput).

**Estimate.** Removing only the timed build from the trial gives 2299 → 2254.15 s (+1.99% throughput). This holds other startup, imports, warmup and teardown fixed and assumes zero cache retrieval cost. A warm job remains unmeasured.

At the measured steady rate, the build alone costs about 2,359 updates of savings. Starting from the actual 200-update allocation gap and holding other costs fixed, estimated break-even is near 2,355 total updates.
