# Compiling the four Hopper extensions in parallel

[Job 10008](tpf-parallel-build.json) used eight CPUs on a single H100 worker. The probe compiled each source twice in private scratch, checked both copies against instruction hashes from [9556](tpf-joint-build-768.json) and [9711](tpf-tri-build-768.json) and imported the four selected files.

| Stage | Wall seconds |
|---|---:|
| Torch import, device setup, sources and commands | 6.256 |
| Eight compilers | 106.624 |
| Original checks and publication | 20.185 |
| Start a fresh interpreter and recheck imports | 5.430 |
| Total | 138.495 |

All eight process lifetimes overlapped for 73.60 s. They used 633.25 CPU s in 106.62 wall s (5.94 CPU cores on average). Timings exclude shell staging and builder interpreter startup. The final check includes the new interpreter's startup and exit. No training ran and the job retained no binaries.

| Extension | First build s | Second build s |
|---|---:|---:|
| forward | 94.504 | 93.350 |
| backward | 106.616 | 106.350 |
| input | 74.075 | 73.659 |
| output | 74.565 | 73.607 |

## Budget for a 200-update allocation

The probe charged **138.49 s** for the parallel build (four sources, two copies each). Two separate five-update replays measured time from rank entry to the epoch across eight ranks. [9477](rank-clock-9477.json) 95.43–95.47 s and [9492](rank-clock-9492.json) 94.03–94.08 s.

The estimates replace only the serial build in each 768-token trial. The first scenario charges the whole build. The second assumes compilation starts at rank entry and can use 94.03 s of setup, the shortest observed interval. Unfinished work delays the first update.

| Seed | Installed / trial jobs | Installed s | Trial s | Serial build s | Assumed overlap s | Exposed build s | Estimated trial s | Gain | Margin for +1% s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 0.00 | 138.49 | 2392.64 | -3.91% | -116.40 |
| 42 | [9812 / 9811](tpf-dual-768-clock.json) | 2299 | 2772 | 517.85 | 94.03 | 44.47 | 2298.61 | +0.02% | -22.38 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 0.00 | 138.49 | 2426.44 | -3.40% | -105.65 |
| 43 | [9836 / 9837](tpf-dual-seed43-768-clock.json) | 2344 | 2809 | 521.06 | 94.03 | 44.47 | 2332.41 | +0.50% | -11.62 |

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
