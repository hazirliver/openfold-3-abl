# Cost of building Hopper attention before training

Each [job](stack-build-clock.json) ran 200 updates at 768 tokens on eight H100s. The launch script writes a UTC marker immediately before srun on the first five jobs. For the last two, the private build runs between that marker and srun. The next boundary is Slurm’s start of the eight-task step. The interval includes process startup and scheduling. All columns are seconds.

| Job | Allocation | Setup and launch | Marker to step | Step | Step overhead | After step |
|---|---:|---:|---:|---:|---:|---:|
| 9358 | 2295 | 52 | 0 | 2206 | 146.2 | 37 |
| 9459 | 2297 | 51 | 0 | 2201 | 146.9 | 45 |
| 9490 | 2302 | 53 | 0 | 2207 | 145.1 | 42 |
| 9518 | 2296 | 51 | 0 | 2208 | 145.8 | 37 |
| 9543 | 2291 | 51 | 0 | 2204 | 143.6 | 36 |
| 9573 | 2594 | 49 | 317 | 2190 | 139.3 | 38 |
| 9574 | 2582 | 50 | 325 | 2170 | 139.3 | 37 |

Step overhead is the time outside updates within the step. Markers and accounting have one-second resolution and can differ by clock offset. A zero can hide a subsecond interval.

Without the private build, the median marker-to-step time was 0 s. Subtracting it from the two build runs gives 317 and 325 s of estimated additional startup. The [matched pair](stack-joint-768-pair.json) saved 105.52 ms/update after warmup and 12 s per allocation. Both arms paid for rebuilding.

Charging only the trial and removing the estimated build time from the control gives 2277 → 2582 s for the full job (-11.81% throughput). At a fixed steady-state gain, 325 s would take about 3,080 updates to recover.

Removing estimated build time from both jobs leaves 20 s for all extra setup on a 200-update run. A warm start would need to fit lookup, verification and loading within that budget to win. This estimate assumes unchanged warmup and teardown. It does not measure the speed of a cached deployment.
