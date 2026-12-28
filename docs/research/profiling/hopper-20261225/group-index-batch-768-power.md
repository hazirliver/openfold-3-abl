# H100 activity with batched indexing at 768 tokens

One eight-H100 host, standard optimizer, control first on both seeds. Each row uses the same updates in both arms, grouped by recycle count. Arrows show control → indexed. Positive savings favor indexing.

| Seed | Recycles | Wins | Saved ms | Min ms | Idle saved ms | GPU active % | W/GPU | Full % | Full and ≥630 W % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | All | 155/180 | +227.1 | +217.4 | +197.2 | 91.01 → 92.83 | 498.3 → 506.7 | 74.8 → 78.5 | 5.6 → 5.1 |
| 42 | 0 | 45/49 | +255.2 | +240.4 | +296.1 | 89.22 → 92.45 | 478.3 → 488.0 | 71.2 → 78.4 | 0.1 → 0.0 |
| 42 | 1 | 41/48 | +253.5 | +210.4 | +145.8 | 90.82 → 92.13 | 493.0 → 501.2 | 74.6 → 76.7 | 4.3 → 3.4 |
| 42 | 2 | 36/43 | +166.6 | +117.8 | +201.9 | 92.15 → 93.99 | 505.2 → 511.6 | 77.3 → 81.1 | 6.9 → 6.8 |
| 42 | 3 | 33/40 | +226.1 | +187.5 | +132.7 | 91.74 → 92.76 | 515.1 → 524.3 | 76.0 → 77.8 | 10.7 → 9.7 |
| 43 | All | 155/180 | +213.5 | +197.4 | +127.2 | 91.26 → 92.36 | 499.3 → 507.8 | 75.0 → 76.5 | 4.8 → 5.6 |
| 43 | 0 | 42/49 | +192.0 | +159.1 | +142.9 | 89.71 → 91.17 | 479.4 → 486.5 | 69.7 → 73.9 | 0.2 → 0.1 |
| 43 | 1 | 37/39 | +313.1 | +268.6 | +118.0 | 90.94 → 91.90 | 488.5 → 501.1 | 73.7 → 73.6 | 2.4 → 2.7 |
| 43 | 2 | 32/39 | +147.5 | +105.3 | +127.6 | 91.39 → 92.51 | 506.6 → 511.4 | 75.0 → 76.7 | 5.8 → 7.0 |
| 43 | 3 | 44/53 | +208.6 | +182.2 | +119.1 | 92.45 → 93.37 | 515.0 → 524.4 | 79.7 → 80.0 | 8.8 → 10.3 |

Wins compare mean rank time on an update. Savings average those differences. Min omits each adjacent pair of 15-update blocks and reports the smallest remaining mean saving. The official throughput comparison uses the slowest cumulative rank over updates 221–400.

Activity is time weighted. Idle time uses its complement. Counter watts divide total energy by total board time. Full counts readings at 100% activity. The final column also requires at least 90% of the 700 W board limit in the same reading. Collectives can count as active. Two-second sampling limits resolution within one update.

- [Seed 42 matrices](group-index-batch-768-power.json), [jobs 9725 and 9726](group-index-batch-768-pair.json), [rank blocks](group-index-batch-768-pair-blocks.json)
- [Seed 43 matrices](group-index-batch-768-seed43-power.json), [jobs 9783 and 9784](group-index-batch-768-seed43-pair.json), [rank blocks](group-index-batch-768-seed43-pair-blocks.json)
