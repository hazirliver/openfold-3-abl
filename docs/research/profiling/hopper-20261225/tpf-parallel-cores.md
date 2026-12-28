# Compiling the four Hopper extensions in parallel

[Job 10009](tpf-parallel-cores.json) requested 16 CPUs on a single H100 worker. The probe compiled each source twice in private scratch, checked both copies against instruction hashes from [9556](tpf-joint-build-768.json) and [9711](tpf-tri-build-768.json) and imported the four selected files.

| Stage | Wall seconds |
|---|---:|
| Torch import, device setup, sources and commands | 6.258 |
| Eight compilers | 85.655 |
| Original checks and publication | 20.244 |
| Start a fresh interpreter and recheck imports | 5.375 |
| Total | 117.531 |

All eight process lifetimes overlapped for 52.19 s. They used 461.51 CPU s in 85.65 wall s (5.39 CPU cores on average). Timings exclude shell staging and builder interpreter startup. The final check includes the new interpreter's startup and exit. No training ran and the job retained no binaries.

| Extension | First build s | Second build s |
|---|---:|---:|
| forward | 73.621 | 69.795 |
| backward | 84.539 | 85.645 |
| input | 52.211 | 52.264 |
| output | 53.529 | 53.672 |

## Comparison with eight allocated CPUs

[10008](tpf-parallel-build.md) and 10009 ran on the same worker. The latter task saw 8 distinct package and core pairs across 16 allocated threads. The launcher checked a different single CPU for each compiler process. The earlier job did not record affinity. These are single trials with different placement policies and CPU counts. The second used a Slurm step, outside the timer.

Compiler wall time changed from 106.62 to 85.65 s. Total time changed from 138.49 to 117.53 s. The compiler processes used 633.25 and 461.51 CPU seconds respectively.

## Budget for a 200-update allocation

The probe charged **117.53 s** for the parallel build (four sources, two copies each). Two separate five-update replays measured time from rank entry to the epoch across eight ranks. [9477](rank-clock-9477.json) 95.43–95.47 s and [9492](rank-clock-9492.json) 94.03–94.08 s.

The estimates replace only the serial build in each 768-token trial. The first scenario charges the whole build. The second assumes compilation starts at rank entry and can use 94.03 s of setup, the shortest observed interval. Unfinished work delays the first update.

| Seed | Installed / trial jobs | Installed s | Trial s | Serial build s | Assumed overlap s | Exposed build s | Estimated trial s | Gain | Margin for +1% s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 0.00 | 117.53 | 2371.68 | -3.06% | -95.44 |
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 94.03 | 23.50 | 2277.65 | +0.94% | -1.41 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 0.00 | 117.53 | 2405.47 | -2.56% | -84.68 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 94.03 | 23.50 | 2311.45 | +1.41% | +9.35 |

To gain at least 1% throughput on both seeds, the build can add at most 22.09 s without overlap or 116.12 s with the assumed setup window. A negative margin misses that target. These projections hold all other costs fixed. The current launcher verifies builds before training starts. Actual setup overlap, CPU contention and rank synchronization costs remain unmeasured on this workload.

### How long was setup in the dual-kernel trials?

The [job step estimates](tpf-parallel-setup.json) use the rank with the longest cumulative update time in each run. The serial build finished before the step began. Seconds below exclude that build.

| Job | Step | Before updates | 200 updates | After updates | Sensor anchor spread |
|---|---:|---:|---:|---:|---:|
| 9812 | 2210 | 101.40 | 2063.47 | 45.13 | 0.020 |
| 9811 | 2162 | 97.10 | 2019.78 | 45.12 | 0.043 |
| 9836 | 2250 | 101.21 | 2103.67 | 45.12 | 0.024 |
| 9837 | 2191 | 98.14 | 2048.75 | 44.11 | 0.043 |

The final monitor file timestamp anchors each rank's monotonic clock. Subtract the last sample lag and the duration of the 200 updates to estimate time from step start to epoch start. Slurm resolves whole seconds. The spread measures differences between the eight anchors. It cannot bound shared clock offsets or file write delays. Step startup includes rank launch, so only part of it may be available to a compiler.
