# H100 activity with ordered FP32 additions on two nodes at 768 tokens

[Fused job 9954 ran before original 9955](stack16-adds-768-pair.json). Columns read original → fused. Both ran with background delivery and the standard optimizer. The [board data](stack16-adds-768-power.json) cover 2,880 rank updates per arm on 16 H100s. Each node contributes eight ranks in the same placement across runs. Recycle rows combine both nodes.

| Scope | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both nodes | 165/180 | +402.6 | +391.2 | +19.8 | +382.9 | 91.57 → 91.42 | 488.9 → 489.2 | 75.5 → 74.8 | 4.2 → 5.1 |
| Node A | 166/180 | +402.7 | +391.3 | +11.7 | +391.0 | 91.67 → 91.44 | 485.4 → 485.9 | 76.1 → 74.9 | 4.4 → 5.1 |
| Node B | 165/180 | +402.6 | +391.1 | +27.8 | +374.8 | 91.46 → 91.40 | 492.3 → 492.5 | 74.9 → 74.7 | 4.0 → 5.1 |
| Recycles 0 | 44/49 | +404.9 | +351.5 | -3.6 | +408.6 | 90.30 → 89.79 | 468.1 → 466.8 | 71.5 → 70.5 | 0.0 → 0.0 |
| Recycles 1 | 45/48 | +433.6 | +397.3 | +25.6 | +407.9 | 90.85 → 90.70 | 486.4 → 486.2 | 73.8 → 74.0 | 2.3 → 3.8 |
| Recycles 2 | 40/43 | +306.4 | +271.1 | +57.6 | +248.8 | 92.23 → 92.56 | 497.9 → 495.9 | 77.5 → 77.3 | 6.2 → 6.7 |
| Recycles 3 | 36/40 | +466.3 | +411.6 | +0.7 | +465.6 | 92.79 → 92.50 | 501.6 → 506.1 | 79.1 → 77.0 | 7.9 → 9.4 |

Wins compare mean rank time on the same update. Positive savings favor fusion. Min drops each adjacent pair of [15-update blocks](stack16-adds-768-pair-blocks.json) in turn and reports the smallest mean saving. Training throughput uses the slowest cumulative rank over updates 221–400. Node differences share the same synchronization barriers.

Idle and active time estimates split mean rank time using integrated GPU activity. Active time includes collective waits. Counter watts divide total energy by total board time. Full counts readings at 100% activity. The last column also requires at least 90% of the 700 W limit in that reading. Two-second samples can miss short peaks.
