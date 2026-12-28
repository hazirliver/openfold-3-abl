# Where does the gradient synchronization interval go?

With batched indexing, the average GPU spent **660 ms** in the sync wrapper. **509 ms** of that preceded the latest rank’s entry. Across all eight GPUs, **158 ms** elapsed between the latest entry and the last exit. Early entrants can do useful work or wait. Event timing alone cannot distinguish the two.

## Measured stream time in ms per update

| Job | Backward | Sync before last entry | Sync after last entry | All ranks in sync | Last entry to last exit |
|---|---:|---:|---:|---:|---:|
| [9718](group-index-batch-768-sync-9718.json) | 4909.78 | 544.49 | 151.03 | 145.60 | 163.76 |
| [9723](group-index-batch-768-sync-9723.json) | 4907.48 | 508.69 | 151.48 | 147.30 | 158.05 |

The first three durations average ranks. The last two use a single wall interval per update. All ranks in sync measures the intersection of all wrappers. It is part of the last column. Both include local work and can include waiting on other streams.

## Power during these intervals

| Job | Interval | Active | Counter W | Gauge W | Shifted counter W | Full and ≥630 W |
|---|---|---:|---:|---:|---:|---:|
| 9718 | Backward | 99.07% | 559.4 | 548.6 | 556.1–561.1 | 21/8,892 |
| 9718 | Sync before | 88.37% | 139.8 | 347.9 | 139.8–155.1 | 0/989 |
| 9718 | Sync after | 88.43% | 163.1 | 297.3 | 154.2–169.3 | 0/285 |
| 9718 | Other | 82.77% | 477.4 | 459.3 | 474.6–481.5 | 711/7,858 |
| 9723 | Backward | 99.04% | 559.3 | 553.3 | 555.9–561.0 | 46/8,899 |
| 9723 | Sync before | 88.47% | 140.6 | 350.3 | 140.6–158.1 | 0/924 |
| 9723 | Sync after | 87.43% | 164.3 | 308.3 | 155.4–165.6 | 0/281 |
| 9723 | Other | 84.04% | 494.8 | 471.2 | 491.6–499.4 | 843/7,542 |

The four intervals partition the calibrated current stream. Totals match the [original clock](stack-compile-768-index-clock.json) and [batched clock](group-index-batch-768-clock.json). Each covers updates 221–244 on eight GPUs with instrumentation. Other includes gaps. Activity can include collective waits. Joint counts use the power gauge. The direct gauge and energy counter disagree most during short intervals. The shifted range moves energy boundaries by one sample in either direction and includes the centered estimate on the same interior window. It cannot correct sensor lag.

## Projected savings in ms per update

| Job | Backward −1% | −2% | −5% | Sync tail −25% | −50% |
|---|---:|---:|---:|---:|---:|
| 9718 | 51.3 | 102.5 | 256.3 | 40.9 | 81.9 |
| 9723 | 51.0 | 102.0 | 255.1 | 39.5 | 79.0 |

The backward model shortens each measured backward interval by the given fraction and reselects the latest arrival on each update. The sync model shortens the last entry to last exit interval directly. Both assume full exposure and unchanged work elsewhere. Evaluate them separately.

Saving 100 ms after batching would require cutting 63.3% of the sync tail or about 2% of backward. A backward change must also cover any new overhead. Confirm the ranking after fusion and check speed on a clean pair before attributing a gain.
