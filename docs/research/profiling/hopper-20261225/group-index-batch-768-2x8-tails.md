# Why p95 and sustained throughput differ on 16 H100s

The [seed-43 pair](group-index-batch-768-2x8-seed43-pair.json) won all [12 blocks](group-index-batch-768-2x8-seed43-pair-blocks.json) but raised single-update p95. The p95 of the median rank barely moved. The p95 across two consecutive updates improved. The [seed-42 pair](group-index-batch-768-2x8-pair.json) improved all three.

Seconds per update, control first within each pair. The official p95 uses the slowest rank on each of 180 updates and takes the tenth largest duration. The other p95 columns use the median rank or the slowest cumulative rank over each sliding window. The final column averages the ten slowest single updates in each job.

| Job | Official p95 | Median rank p95 | 2 updates p95 | 15 updates p95 | Slowest 10 mean |
|---|---:|---:|---:|---:|---:|
| [9888](group-index-batch-768-2x8-power.json) | 12.077 | 12.024 | 11.685 | 10.496 | 12.460 |
| [9889](group-index-batch-768-2x8-power.json) | 11.603 | 11.581 | 11.299 | 10.186 | 11.875 |
| [9893](group-index-batch-768-2x8-seed43-power.json) | 11.956 | 11.859 | 11.675 | 10.817 | 12.269 |
| [9892](group-index-batch-768-2x8-seed43-power.json) | 12.118 | 11.858 | 11.611 | 10.599 | 12.280 |

Omitting each matching block of 15 updates in turn on seed 43 left the single-update p95 change between +88 and +218 ms. No one block explains the regression.

## Do long rank timings persist?

Count updates 221–399 where the slowest rank exceeded the median by the indicated threshold. For gaps above 500 ms, count how often the update reached the official p95. Also check that same rank against the next update's median. Reversal means its next measured duration was over 500 ms shorter than the median. The residual is the median absolute sum of the two signed gaps.

| Job | >250 ms | >500 ms | >700 ms | >500 ms and ≥p95 | Reversals | Residual ms |
|---|---:|---:|---:|---:|---:|---:|
| [9888](group-index-batch-768-2x8-power.json) | 6 | 6 | 5 | 2 | 6/6 | 17.7 |
| [9889](group-index-batch-768-2x8-power.json) | 5 | 5 | 4 | 0 | 5/5 | 19.6 |
| [9893](group-index-batch-768-2x8-seed43-power.json) | 4 | 4 | 4 | 2 | 4/4 | 15.3 |
| [9892](group-index-batch-768-2x8-seed43-power.json) | 8 | 8 | 7 | 4 | 8/8 | 21.6 |

The [host callback](../../../../scripts/openbind/metrics.py) synchronizes the device at warmup end and the last batch. It times successive callbacks locally. Ranks can cross timing boundaries at different instants, then wait for peers. Every large gap reversed here. That pattern can inflate single-step maxima even when several updates together get faster. The counters do not identify the cause of a pause. Check synchronized timestamps before attributing it to the host, GPU or interconnect. Thresholds are exploratory and overlapping windows share observations.
