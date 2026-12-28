# Starting TurboPairFormer compilation alongside training

Each five-update shadow kept the original outputs and checked 40 draws on eight H100s at 768 tokens. Times are seconds. Offsets start at coordinator entry after the wrapper. Each boundary uses its last rank.

| Job | Mode | Wrapper | srun | Ready | Epoch arrival | Exposed wait | Verified | Released | First install complete | Step exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10037 | serial | 0.706 | 106.850 | 106.850 | 204.752 | 0.000 | 204.762 | 204.763 | 216.290 | 378.962 |
| 10038 | concurrent | 0.713 | 0.003 | 114.687 | 100.834 | 13.853 | 114.732 | 114.733 | 118.015 | 281.273 |

## Incremental cost

Through release, **+17.543 s** equals the concurrent cold start (115.446 s) less the serial setup (97.902 s). This includes 0.716 s to launch ranks, +2.928 s of setup variation, 13.853 s of remaining build and 0.046 s for detection, verification and release.

Through installation the estimate is **+9.299 s**. This adds only the change in time from release to the last completed first installation. This interval includes first-batch preparation. Both trials already included installation.

## Projection for 200 updates

Replace the historical trial build with the estimated charge, holding other costs fixed. Credit no negative charge. The budget is the largest delay consistent with a 1% gain over installed kernels.

| Seed | Budget s | Release margin s | Release gain | Install margin s | Install gain |
|---|---:|---:|---:|---:|---:|
| [42](tpf-dual-768-clock.json) | 22.091 | +4.547 | +1.20% | +12.792 | +1.57% |
| [43](tpf-dual-seed43-768-clock.json) | 32.849 | +15.306 | +1.67% | +23.550 | +2.04% |

The release estimate is **within** budget for both seeds. The estimate through installation is **within** budget for both seeds. Setup variability and whole-second allocation clocks limit precision. Only a matched full training run can establish allocation throughput.
