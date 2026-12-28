# H100 activity with two-node indexing at 768 tokens

[Control 9888 → indexed 9889](group-index-batch-768-2x8-pair.json) with background delivery and the standard optimizer. The [board data](group-index-batch-768-2x8-power.json) cover 2,880 rank updates per arm on 16 H100s. Each node contributes eight ranks in the same placement across runs. Recycle rows combine both nodes.

| Scope | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both nodes | 149/180 | +213.2 | +185.1 | +79.7 | +133.5 | 91.67 → 92.30 | 490.2 → 498.3 | 75.8 → 76.3 | 4.5 → 4.5 |
| Node A | 150/180 | +213.2 | +185.1 | +34.4 | +178.8 | 91.85 → 92.02 | 487.0 → 495.1 | 76.2 → 75.2 | 4.6 → 4.0 |
| Node B | 149/180 | +213.1 | +185.2 | +125.0 | +88.2 | 91.49 → 92.57 | 493.4 → 501.4 | 75.4 → 77.5 | 4.4 → 5.0 |
| Recycles 0 | 41/49 | +197.7 | +170.9 | +78.2 | +119.6 | 90.64 → 91.33 | 469.1 → 475.1 | 73.1 → 72.7 | 0.1 → 0.0 |
| Recycles 1 | 36/48 | +134.0 | +102.7 | +28.5 | +105.5 | 91.30 → 91.48 | 488.3 → 494.7 | 74.7 → 74.2 | 3.1 → 2.8 |
| Recycles 2 | 37/43 | +247.9 | +211.6 | +139.7 | +108.2 | 91.75 → 92.91 | 497.2 → 506.2 | 76.2 → 78.9 | 5.9 → 6.1 |
| Recycles 3 | 35/40 | +289.6 | +242.7 | +78.4 | +211.3 | 92.90 → 93.40 | 504.6 → 515.4 | 79.0 → 79.4 | 8.6 → 8.7 |

Wins compare mean rank time on the same update. Positive savings favor indexing. Min drops each adjacent pair of [15-update blocks](group-index-batch-768-2x8-pair-blocks.json) in turn and reports the smallest mean saving. Training throughput uses the slowest cumulative rank over updates 221–400. Node differences share the same synchronization barriers.

Idle and active time estimates split mean rank time using integrated GPU activity. Active time includes collective waits. Counter watts divide total energy by total board time. Full counts readings at 100% activity. The last column also requires at least 90% of the 700 W limit in that reading. Two-second samples can miss short peaks.
