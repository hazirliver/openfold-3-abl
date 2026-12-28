# Clipping on eight H100s at 768 tokens

Each comparison matches 200 updates × 8 ranks, including warmup. A draw clips above 10. Ordered additions and the incremental softmax share the batched optimizer. The last three columns use only draws at or below 10 in both arms. Signed changes are trial minus control.

| Seed | Change | Jobs | Clips | Both clipped | Neither | Mean Δ norm | Mean absolute norm gap | Mean absolute loss gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Additions | [9588 → 9589](stack-loop-adds-768-clips.json) | 5 → 5 | 1 | 1591 | -0.01229 | 0.13639 | 0.004404 |
| 42 | Softmax | [9625 → 9626](stack-softmax-768-clips.json) | 6 → 1 | 0 | 1593 | -0.00505 | 0.12010 | 0.004428 |
| 43 | Additions | [9669 → 9670](stack-seed43-adds-768-clips.json) | 4 → 5 | 1 | 1592 | -0.00632 | 0.10987 | 0.004507 |
| 43 | Softmax | [9705 → 9706](stack-seed43-softmax-768-clips.json) | 8 → 8 | 1 | 1585 | +0.00576 | 0.11809 | 0.004454 |

Three [seed-42 controls](stack-variation-768-loop-adds.json) gave 0.145821–0.152794 in absolute norm gap and 0.004698–0.004882 for loss. They share runs and include different placements. They give context only.

The ordered-addition trial and the softmax control repeat the same configuration on the same draw schedule within a seed. Jobs 9589 and 9625 clipped 5 and 6 draws with 0 positions in common. Jobs 9670 and 9705 clipped 5 and 8 draws with 1 positions in common.

## Sensitivity to the largest preclip norm in either arm

Both mean columns compare all draws with the other 1,599. The last column gives the loss change on the omitted draw alone.

| Jobs | Update / rank | Norm at peak | Mean Δ norm | Mean Δ capped norm | Δ loss at peak |
|---|---|---:|---:|---:|---:|
| 9588 → 9589 | 400 / 7 | 191.43 → 0.41 | -0.10154 → +0.01785 | -0.01636 → -0.01038 | +0.00453 |
| 9625 → 9626 | 243 / 0 | 61.39 → 1.42 | -0.09116 → -0.05371 | -0.03119 → -0.02585 | -0.00867 |
| 9669 → 9670 | 226 / 7 | 1.65 → 69.77 | +0.06016 → +0.01760 | +0.00335 → -0.00188 | -0.01461 |
| 9705 → 9706 | 270 / 6 | 71.20 → 1.30 | -0.04404 → -0.00035 | +0.00696 → +0.01241 | +0.02211 |

Omitting the extreme draw is a sensitivity check. The training runs include every draw. Capping each scalar norm at 10 cannot recover gradient direction or the optimizer update. Keep the two seeds separate.
