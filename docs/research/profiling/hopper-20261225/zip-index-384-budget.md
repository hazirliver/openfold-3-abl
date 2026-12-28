# 384-token post-rollout budget

## Measured stock comparisons

| Crop | Change | Jobs | Saved ms/update | Throughput |
|---:|---|---|---:|---:|
| 384 | Stock → ordered | [9437 → 9438](zip-wide-12-index-receiver.json) | 51.29 | +1.28% |
| 384 | Stock → ordered | [9465 → 9464](zip-wide-12-index-receiver-reverse.json) | 29.02 | +0.72% |
| 768 | Stock → batched | [9725 → 9726](group-index-batch-768-pair.json) | 227.13 | +2.34% |
| 768 | Stock → batched | [9874 → 9873](group-index-batch-768-reverse-pair.json) | 169.39 | +1.74% |

Neither comparison measures stock → batched at 384. The 384 runs used an earlier training setup. The 768 runs change both the crop and workload.

## Hypothetical earlier gradient sync

[9595](zip-wide-12-suffix-phases.json) uses stock indexing. Both archived source files match the stock SHA-256 prefix `7f51dea4`. Post-rollout averaged 136.31 ms per rank and 174.55 ms on the last rank. This stream interval includes other work and submission gaps.

Cut the entire interval proportionally on every rank in the [measured window](zip-index-384-window.json). Begin at step 221 with zero lead and reselect the last rank on each update. Readiness advances by τ times the prior lead, with existing delivery slack retained. Cells show the final lead divided by updates in ms (last-rank changes).

| Updates | Cut | τ = 0 | τ = ½ | τ = 1 |
|---:|---:|---:|---:|---:|
| 109 | 25% | 26.24 (5) | 29.19 (6) | 42.34 (5) |
| 109 | 40% | 41.72 (6) | 46.13 (7) | 67.22 (6) |
| 109 | 50% | 52.04 (7) | 57.42 (8) | 83.74 (7) |
| 109 | 60% | 61.80 (10) | 68.14 (11) | 99.68 (10) |
| 180 | 25% | 11.12 (8) | 26.86 (8) | 43.41 (6) |
| 180 | 40% | 13.54 (10) | 34.15 (11) | 69.12 (8) |
| 180 | 50% | 15.16 (11) | 38.88 (12) | 86.17 (9) |
| 180 | 60% | 16.77 (14) | 42.32 (16) | 102.88 (12) |

Rank 3 had 2.641 and 0.989 s of delivery slack on steps 385 and 386. With a 50% cut and τ = ½, modeled lead falls from 11.116 to 8.542 to 5.627 s. Even removing the entire interval gives 22.79 / 50.48 / 168.05 ms/update over 180 updates for τ = 0 / ½ / 1.

## Cut needed for 1% more throughput

Using the longer of [9528](zip-wide-12-suffix-gc.json) and [9569](zip-wide-12-suffix-gc-reverse.json) for each clock requires 38.63 ms/update in steady state and 10.267 s per [allocation](scorecard-allocations.json). Both require 57.04 ms/update over 180 timed updates with zero warmup credit and no extra costs. The 109-step screen extrapolates its rate. The full window uses steps 221–400 directly.

| Updates | Target | τ = 0 | τ = ½ | τ = 1 |
|---:|---|---:|---:|---:|
| 109 | Steady | 37.1% | 33.4% | 22.8% |
| 109 | Both | 55.2% | 49.7% | 33.9% |
| 180 | Steady | unreachable | 49.5% | 22.3% |
| 180 | Both | unreachable | unreachable | 33.0% |

Cuts round up to 0.1 percentage points. All other work and overlap are held fixed. A matched training comparison must verify throughput and replay.
