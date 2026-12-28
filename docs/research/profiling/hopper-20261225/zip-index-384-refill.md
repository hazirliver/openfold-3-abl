# Earlier input requests and the 384-token index budget

Job 9595 used one ordered input worker per rank, depth 12, scheduled collections, retained activations and stock indexing. The [host waits](zip-index-384-refill.json) and [arrival clocks](zip-index-384-window.json) cover 180 updates on eight H100s. The first 12 draws per rank get no credit for changes before update 221.

The host span exceeded the receiver interval by 0.969 ms at the median and at most 4.137 ms. Of 1,344 comparisons, the preceding delivery followed refill in 1,083, earlier in 261 and ambiguous in 0.

## Modeled milliseconds saved per update

Cut the whole post-rollout interval by the fraction shown. The [fixed and responsive cases](zip-index-384-budget.md) move delivery times by zero and the full trainer lead. The refill model instead propagates advances in the later of the previous delivery and the request for new work 12 draws back. Low and high include uncertainty in host timestamps and the refill instant. The last columns add 20 or 50 ms of service per delivery after the first 12 and use the lower estimate.

| Cut | Fixed | Refill low | Refill high | Responsive | +20 ms | +50 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 11.120 | 30.935 | 30.935 | 43.409 | 24.268 | 14.268 |
| 40% | 13.541 | 45.035 | 45.035 | 69.116 | 38.369 | 28.369 |
| 50% | 15.156 | 54.356 | 54.356 | 86.174 | 47.689 | 34.906 |
| 60% | 16.770 | 63.323 | 63.323 | 102.880 | 56.657 | 37.009 |

With a 50% cut, lower estimated lead at updates 384 → 385 → 386 is 10.904 → 10.040 → 8.413 seconds. For 1% more steady throughput the lower model needs a 33.2% cut with unchanged service. For 1% on both clocks it needs 57.04 ms/update. The required cuts are 53.0% / 60.5% / unreachable with 0 / 20 / 50 ms added service. No startup cost or warmup gain.

## Limits

The model shifts each request by the prior final synchronization gain and reselects the last rank. It holds the remaining time from release to readiness fixed except for the stated delays. Readiness is recorded after interprocess transfer. Worker execution can overlap that transfer. The interval covers clock uncertainty under these assumptions only. Post-rollout includes work outside indexing. A matched comparison must establish the actual saving, delivery behavior and training quality.
