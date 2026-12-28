# Checking the Hopper extensions as compilation finishes

[Job 10010](tpf-parallel-pipeline.json) and [10009](tpf-parallel-cores.md) ran on the same worker with one H100 and 16 allocated CPU threads. The new probe saw 8 physical cores and bound the eight compilers to distinct cores. Each frozen builder checked both replicas against the instruction hashes from [9556](tpf-joint-build-768.json) and [9711](tpf-tri-build-768.json). A clean process checked all four imports. Neither probe trained a model or retained any libraries.

| Measured seconds | 10009 | 10010 | Change |
|---|---:|---:|---:|
| Torch import, device setup, sources and commands | 6.258 | 5.122 | -1.136 |
| Compiler wave | 85.655 | 85.960 | +0.305 |
| Checks and publication after the wave | 20.244 | 8.649 | -11.595 |
| Fresh interpreter and imports | 5.375 | 5.533 | +0.158 |
| Total | 117.531 | 105.264 | -12.267 |

The new wave ends at the last observed compiler exit. Job 10009 included final hashing and pool shutdown in the wave. Those costs now fall into the remaining time if they extend past the last exit. Both totals exclude shell staging, Slurm step launch and builder interpreter startup. Each row compares single trials.

The eight compiler processes overlapped for 51.89 s. Child processes used 476.77 CPU seconds, including compilers and inspection tools before the fresh import.

## Time inside the eight binary inspections

Of 20.705 s inside the original inspection functions, 12.094 s ran before the last compiler finished and 8.611 s after. These intervals are already included in the total. Overlap alone cannot establish the wall time saved. Times below start at compiler pool entry.

| Extension | Copy | Compiler finish s | Check start s | Check end s |
|---|---:|---:|---:|---:|
| input | 1 | 51.912 | 51.917 | 52.902 |
| input | 2 | 51.983 | 52.904 | 53.861 |
| output | 1 | 53.278 | 53.868 | 54.872 |
| output | 2 | 53.125 | 54.874 | 55.884 |
| forward | 1 | 73.624 | 73.629 | 77.205 |
| forward | 2 | 69.828 | 77.216 | 80.726 |
| backward | 1 | 84.901 | 84.907 | 89.683 |
| backward | 2 | 85.960 | 89.694 | 94.582 |

## Projected cold training cost with and without setup overlap

The probe charged **105.26 s** for the parallel build (four sources, two copies each). Two separate five-update replays measured time from rank entry to the epoch across eight ranks. [9477](rank-clock-9477.json) 95.43–95.47 s and [9492](rank-clock-9492.json) 94.03–94.08 s.

The estimates replace only the serial build in each 768-token trial. The first scenario charges the whole build. The second assumes compilation starts at rank entry and can use 94.03 s of setup, the shortest observed interval. Unfinished work delays the first update.

| Seed | Installed / trial jobs | Installed s | Trial s | Serial build s | Assumed overlap s | Exposed build s | Estimated trial s | Gain | Margin for +1% s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 0.00 | 105.26 | 2359.41 | -2.56% | -83.17 |
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 94.03 | 11.24 | 2265.38 | +1.48% | +10.85 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 0.00 | 105.26 | 2393.21 | -2.06% | -72.41 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 94.03 | 11.24 | 2299.18 | +1.95% | +21.61 |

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
