# How gradient synchronization affects H100 power readings

On the delivery run, the fitted increase was **8.20 W per 1,000 additional rows**. Excluding synchronization left **3.87 W**. The difference accounts for 53% of the slope. During synchronization the activity gauge averaged 89% while counter power averaged 150 W.

Slopes per 1,000 additional compiled input rows. Each run covers 24 updates × eight GPUs. The fit subtracts board and update effects. A later sync entry leaves less time waiting for other ranks.

| Job | Arrival ms | Backward ms | Sync ms | Whole W | Before sync W | Sync contribution W | Active points |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9333 | +157.09 | +55.55 | -157.04 | +7.97 | +2.41 | +5.56 | -0.35 |
| 9349 | +119.18 | +55.60 | -118.81 | +8.20 | +3.87 | +4.33 | +0.03 |

Each interval runs from the previous gradient sync exit to the current exit. The first begins at the clock anchor. Before-sync power excludes the final synchronization. Its difference from whole-interval power captures both the duration and intensity of sync, including local work. Counter boundaries are interpolated at about 105 ms resolution. The final optimizer tail is reconciled separately.

9333 uses synchronous input. 9349 uses background delivery. Both traces include instrumentation. These associations cannot predict the gain from eliminating waiting. Recheck any speed claim on clean runs.

## Projected savings after accounting for the slowest rank

The [four height-sensitive kernels](stack-compile-768-shape-budget.json) cost a median 2.014 ms per million squared-height units across five profiled steps on one GPU. Scale the estimate by each rank’s observed height squared, subtract a fraction of that cost from its entry time and find the latest rank again. This assumes full exposure, unchanged overlaps and no extra dispatch or indexing cost. Some inputs extend beyond the fit range. Treat the estimates as hypotheses.

| Job | Kernel cost cut | Projected ms saved/update | Rank changed |
|---|---:|---:|---:|
| 9333 | 50% | 65.9 | 0/24 |
| 9333 | 75% | 98.9 | 0/24 |
| 9349 | 50% | 69.9 | 1/24 |
| 9349 | 75% | 104.5 | 2/24 |

[Synchronous trace](stack-power-768-sync-9333.json) · [Delivery trace](stack-power-768-sync-9349.json) · [Seven clean runs](stack-power-768-height.md)
