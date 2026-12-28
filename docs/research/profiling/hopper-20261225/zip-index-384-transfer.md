# Will batched indexing pay off at 384 tokens?

**Synthetic estimate.** The central case saves 58.18 ms/update. The [1% requirement](zip-index-384-refill.md) is 57.04 ms/update including startup. An extra 3.42 ms of service per delivery after the initial queue fills would erase that margin. [Measurements on real draws](#recheck-with-the-40-real-draws) support testing the change on the retained training configuration.

## Check against the 768-token clocks

The [sorted microbenchmark](group-index-batch-768.json) saved 277.49 µs/table. Compare that estimate with the observed change in call duration on the stream in [9718](stack-compile-768-index-clock.json) and [9723](group-index-batch-768-clock.json). The proxy multiplies the [earlier mean table count](group-index-batch-768-live.json) by the ratio of this rank’s post-rollout time to the overall mean. Cap the count at the crop size and the saving at that rank’s post-rollout time.

| Input | Mean saved, ms | Mean absolute error, ms | New last rank, ms |
|---|---:|---:|---:|
| Observed durations | 144.04 | 0.00 | 209.59 |
| Recorded table counts | 140.27 | 7.02 | 206.79 |
| Capped proxy | 145.50 | 11.33 | 206.54 |

The first two columns cover 192 rank updates. The last applies each change to the original arrival times and reselects the slowest rank on each of 24 updates. All three last-rank numbers are projections. Both [clean runs](zip-index-384-budget.md) saved 169–227 ms/update.

## Project onto the 384-token queue

Assume 330.275 tables per call, half the mean group count in [9157](group-index-smoke.json) if both sides had equal groups. Apply the same capped proxy to [9595](zip-index-384-window.json) and replay 180 updates at depth 12. Vary the [synthetic saving](group-index-batch-384.json) by ±20%. Columns give ms saved per update for three added service costs.

| µs saved/table | Unchanged | +10 ms | +20 ms |
|---:|---:|---:|---:|
| 206.77 | 48.00 | 44.66 | 41.33 |
| 258.47 | 58.18 | 54.85 | 51.51 |
| 310.16 | 68.36 | 65.03 | 60.04 |

With no rank dependence and unchanged service, the estimate drops to 53.56 ms/update. The capped proxy needs 252.68, 269.60 or 286.53 µs/table at those costs. Compare both timing orders on real draws with these values. The synchronized prefix can screen the idea. Only clean training can establish throughput and queue behavior.

## Recheck with the 40 real draws

[10056](zip-index-384-prefix.md) confirmed 330.275 tables per draw. Use the measured savings per table from each timing order in the same model. The first numeric column is measured. Other values are estimates in ms/update except the last column, which gives extra service time in ms/delivery at the 1% crossing.

| First | µs/table | Unchanged | +10 ms | +20 ms | Fixed count | Crossing |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 278.23 | 62.07 | 58.74 | 55.41 | 57.08 | 15.10 |
| Batched | 277.15 | 61.86 | 58.53 | 55.19 | 56.89 | 14.46 |

Both orders justify a clean test. At +20 ms both miss the target. With the same table count on every rank the estimates straddle the threshold even at unchanged service. The prefix used a different reader, synchronized repeated calls and no retained blocks. Measure the real training difference before adopting this change.
