# H100 activity with ordered FP32 additions at 768 tokens

[Original 9939 → fused 9940](stack-seed43-plain-adds-768-pair.json), training seed 43, standard optimizer and background delivery on eight H100s. Each row compares the same updates across both arms. The [board measurements](stack-seed43-plain-adds-768-power.json) cover 1,440 rank updates per arm.

| Recycles | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 160/180 | +329.7 | +314.9 | +17.2 | +312.5 | 91.71 → 91.61 | 508.4 → 505.8 | 75.5 → 75.3 | 11.5 → 11.9 |
| 0 | 44/49 | +325.1 | +298.8 | +101.3 | +223.8 | 90.37 → 91.22 | 489.5 → 484.4 | 71.7 → 73.4 | 4.6 → 4.9 |
| 1 | 37/39 | +403.5 | +316.1 | -21.7 | +425.1 | 91.02 → 90.39 | 498.4 → 497.6 | 73.3 → 71.0 | 8.5 → 8.4 |
| 2 | 33/39 | +277.4 | +245.5 | -10.0 | +287.4 | 92.50 → 92.20 | 513.6 → 510.6 | 76.8 → 76.6 | 13.2 → 13.3 |
| 3 | 46/53 | +318.2 | +275.4 | -11.9 | +330.1 | 92.54 → 92.22 | 524.0 → 522.0 | 78.5 → 78.3 | 16.8 → 17.8 |

A win means lower mean rank time with fusion. Min shows the smallest mean saving after omitting each adjacent pair of [15-update blocks](stack-seed43-plain-adds-768-pair-blocks.json) in turn. Throughput uses the slowest cumulative rank over updates 221–400.

Time-weighted GPU activity splits mean rank time into active and idle estimates. Collective waits can count as active. Counter watts divide energy by board time. Full counts samples at 100% activity. The final column also requires at least 90% of the 700 W limit in that reading. Two-second sampling can miss short peaks.
