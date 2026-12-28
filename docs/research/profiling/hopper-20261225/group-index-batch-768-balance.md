# How much imbalance remains after batching index checks?

[9718](stack-compile-768-index-clock.json) and [9723](group-index-batch-768-clock.json) cover updates 221–244 of the same audited eight-rank schedule. All times are milliseconds per update. Gap measures the last arrival at gradient synchronization minus the mean arrival. Index and outer show the projected savings if the corresponding interval disappeared on each rank and we selected the latest rank again. The outer interval includes the index call.

The [input heights](stack-power-768-height.json) select the three tallest ranks on each update. Hits count how often the latest rank was among them. The [earlier sharing rule](stack-rank-balance.md) moves 200 ms of work from each to a shorter rank and charges 50 ms per participant. Omit one shows the range of means when dropping one update. Budget gives the largest cost per participant consistent with a mean 100 ms gain.

| Job | Clock | Gap | Index | Outer | Hits | Sharing | Faster | Omit one | Budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9718 | host | 544.5 | 255.0 | 303.9 | 23/24 | +130.8 | 22/24 | +129.9 to +138.8 | 82.1 |
| 9718 | stream | 544.5 | 255.0 | 302.1 | 23/24 | +130.8 | 22/24 | +129.9 to +138.8 | 82.1 |
| 9723 | host | 508.7 | 40.6 | 81.8 | 20/24 | +95.5 | 18/24 | +93.1 to +106.7 | 45.1 |
| 9723 | stream | 508.7 | 40.6 | 80.0 | 20/24 | +95.5 | 18/24 | +93.1 to +106.7 | 45.1 |

Only the gap and hits are observations. The projections assume divisible work with no dependency delay and unchanged timing elsewhere. The clocks observe the same updates. Combining these estimates would double count work.
