# Backward and synchronization with batched indexing and ordered additions

Job 10007 verified 352 draws, 11,264 compiled calls and 16,896 fused calls including recomputation. The measured window contains 24 updates on eight H100s after 20 warmups.

| Job | Interval | Mean ms/GPU | GPU active | Counter W | Gauge W | Full and ≥630 W |
|---|---|---:|---:|---:|---:|---:|
| 9723 | Backward | 4907.48 | 99.04% | 559.3 | 553.3 | 46/8,899 |
| 9723 | Sync before | 508.69 | 88.47% | 140.6 | 350.3 | 0/924 |
| 9723 | Sync after | 151.48 | 87.43% | 164.3 | 308.3 | 0/281 |
| 9723 | Other | 4151.45 | 84.04% | 494.8 | 471.2 | 843/7,542 |
| 10007 | Backward | 4660.50 | 98.96% | 561.6 | 551.0 | 15/8,463 |
| 10007 | Sync before | 463.06 | 86.92% | 140.2 | 367.3 | 0/849 |
| 10007 | Sync after | 155.69 | 87.15% | 161.4 | 312.8 | 0/287 |
| 10007 | Other | 4058.43 | 83.56% | 490.1 | 470.4 | 822/7,375 |

The latest rank entering gradient synchronization splits the sync window. Other includes gaps. The [earlier indexed clock](group-index-batch-768-sync.md) ran separately. Placement and instrumentation can affect differences between jobs.

## Projected time savings

| Job | Last entry to last exit, ms | −2% backward, ms | Omit one update, ms | −50% sync tail, ms |
|---|---:|---:|---:|---:|
| 9723 | 158.05 | 102.02 | 101.61–102.24 | 79.02 |
| 10007 | 191.33 | 96.61 | 96.19–96.78 | 95.66 |

Only the first time column is measured. The backward estimate reselects the latest rank after cutting each measured backward time by 2%. Omit one shows sensitivity to each update in turn. The alternative halves the whole last-entry to last-exit interval. Both assume full exposure and no overhead. Use the clean [timing pair](index-adds-768-pair.json) for speed claims.

## Did the slowest exit affect every rank?

Times in ms from the last entry. The median and the mean above use all 24 updates. The last column omits the single longest interval to show how much it affects the mean.

| Job | Median | Longest update | Last rank | Last exit | Other seven exits | Mean without longest |
|---|---:|---:|---:|---:|---:|---:|
| 9723 | 157.19 | 230 | 1 | 175.78 | 149.94–161.30 | 157.28 |
| 10007 | 156.17 | 240 | 3 | 889.94 | 146.05–151.97 | 160.95 |

The wrapper includes local work and waiting. A delayed exit on one rank alone cannot establish the cost of communication.
