# Batched indexing and the last rank at 768 tokens

[9718](stack-compile-768-index-clock.json) and [9723](group-index-batch-768-clock.json) each verified 352 draws against 9310 and 11,264 compiled calls. Over the 192 rank updates the batched checks covered 96,917 of 97,054 keys. 25 of 1,792 decisions fell back to per-table checks.

## Observed means per rank update

| Job | Interval | ms | GPU active | Gauge W | Counter W |
|---|---|---:|---:|---:|---:|
| 9718 | index_call | 174.05 | 77.63% | 363.0 | 241.4 |
| 9723 | index_call | 30.00 | 85.40% | 384.6 | 398.2 |
| 9718 | total | 9953.85 | 91.20% | 494.8 | 494.6 |
| 9723 | total | 9719.10 | 91.90% | 503.8 | 503.7 |

The current-stream interval includes host waits. Power sensors can sample outside short intervals. The total includes the index call.

## Projected advance in gradient synchronization

| Span | Clock | Fixed rank ms | Reselected ms | Median ms | Wins | Rank changes |
|---|---|---:|---:|---:|---:|---:|
| index_call | host | 209.88 | 209.58 | 213.62 | 24/24 | 1/24 |
| index_call | stream | 209.88 | 209.59 | 213.62 | 24/24 | 1/24 |
| post_rollout | host | 208.98 | 205.68 | 215.66 | 24/24 | 1/24 |
| post_rollout | stream | 208.99 | 205.68 | 215.70 | 24/24 | 1/24 |

For each step from 221 through 244, subtract the observed duration change at each rank from its original arrival time. Reselect the latest arrival. The first two columns of times are means. The outer span contains the index call. Both clocks see the same work. Timing changes can reflect unrelated noise between runs.

The projected savings clear the 100 ms screen for a matched training pair. Only a clean comparison can establish training speed.
