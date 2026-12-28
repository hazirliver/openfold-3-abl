# Two-node H100 activity at 768 tokens with training seed 43

[Indexed job 9892 ran before control 9893](group-index-batch-768-2x8-seed43-pair.json). Columns read control → indexed. Both used background delivery and the standard optimizer. The [board data](group-index-batch-768-2x8-seed43-power.json) cover updates 221–400 on the same 16 H100s, 2,880 rank updates per arm. Recycle rows include both nodes.

| Scope | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both nodes | 146/180 | +190.5 | +176.8 | +65.8 | +124.6 | 91.73 → 92.22 | 491.5 → 498.6 | 76.2 → 76.8 | 5.9 → 6.4 |
| Node A | 146/180 | +190.4 | +176.7 | +18.9 | +171.5 | 92.01 → 92.04 | 490.7 → 497.8 | 77.0 → 76.7 | 5.1 → 5.7 |
| Node B | 147/180 | +190.5 | +176.9 | +112.7 | +77.8 | 91.44 → 92.40 | 492.2 → 499.4 | 75.4 → 76.9 | 6.7 → 7.2 |
| Recycles 0 | 40/49 | +176.6 | +140.5 | +37.2 | +139.4 | 90.39 → 90.63 | 471.1 → 480.6 | 72.4 → 71.8 | 0.9 → 1.1 |
| Recycles 1 | 33/39 | +203.5 | +154.7 | +93.0 | +110.6 | 90.89 → 91.67 | 483.1 → 490.4 | 74.3 → 75.7 | 3.9 → 4.6 |
| Recycles 2 | 34/39 | +288.5 | +249.7 | +156.9 | +131.6 | 91.89 → 93.16 | 495.4 → 504.7 | 76.7 → 79.0 | 6.9 → 7.7 |
| Recycles 3 | 39/53 | +121.5 | +97.7 | +5.2 | +116.3 | 93.06 → 93.04 | 508.2 → 512.0 | 79.7 → 79.5 | 9.9 → 10.5 |

A win means indexing reduced mean rank time on that update. Min shows the smallest mean saving after excluding each adjacent pair of [15-update blocks](group-index-batch-768-2x8-seed43-pair-blocks.json) in turn. Throughput depends on the slowest cumulative rank. Both nodes synchronize.

Idle and active times split mean rank time by integrated GPU activity. Collectives can register as active. Counter watts divide energy by total board time. Full counts readings at 100% GPU activity. The last column also requires at least 90% of the 700 W limit on that reading. Two-second sampling can miss brief peaks.
