# Matched 384-token runs with background delivery

Each pair used eight H100s, the wide decoder at depth 12 and seed 42. The schedule rows add a full collection every 12 updates. Other pairs keep that schedule. The lower job number ran first.

| Change | Control → trial | s/update | ms saved | Faster blocks | Omit 30, ms saved | Peak GiB | Clips |
|---|---|---:|---:|---:|---:|---:|---:|
| Schedule | 9483 → 9482 | 4.0427 → 3.9586 | 84.08 | 12/12 | 72.8–96.0 | 24.30 → 24.30 | 1 → 0 |
| Schedule | 9522 → 9523 | 4.0502 → 3.9937 | 56.44 | 10/12 | 45.5–86.5 | 24.30 → 24.30 | 1 → 2 |
| Retain 16 | 9527 → 9528 | 3.9681 → 3.9016 | 66.45 | 11/12 | 49.9–95.8 | 24.30 → 53.61 | 2 → 7 |
| Retain 16 | 9570 → 9569 | 3.9532 → 3.8946 | 58.70 | 10/12 | 42.4–87.8 | 24.30 → 53.61 | 0 → 4 |
| Reuse | 9605 → 9606 | 3.9816 → 3.9240 | 57.58 | 11/12 | 49.5–72.6 | 24.30 → 24.30 | 3 → 3 |
| Reuse | 9632 → 9631 | 3.9792 → 3.9373 | 41.97 | 9/12 | 26.9–67.3 | 24.30 → 24.30 | 2 → 2 |
| Freeze | 9609 → 9610 | 3.9774 → 3.9417 | 35.73 | 11/12 | 15.8–45.9 | 24.30 → 24.30 | 3 → 2 |
| Freeze | 9650 → 9649 | 3.9836 → 3.9652 | 18.41 | 9/12 | 11.8–27.7 | 24.30 → 24.30 | 1 → 5 |

Timing covers updates 221–400 in 15-update blocks. The range omits each adjacent pair of blocks in turn. Peak is allocated GPU memory. Clips count norms above 10 across all 1,600 draws per arm.

| Control → trial | Eval job | Selection ↑ | Δ selection | Δ selection omitting one seed | RMSD ↓ | Δ RMSD |
|---|---:|---:|---:|---:|---:|---:|
| 9483 → 9482 | 9511 | 0.888341 → 0.888167 | -0.000174 | -0.000765 to +0.000476 | 1.020500 → 1.024538 | +0.004038 |
| 9522 → 9523 | 9547 | 0.888701 → 0.889492 | +0.000791 | -0.001531 to +0.001889 | 1.015631 → 1.033675 | +0.018045 |
| 9527 → 9528 | 9554 | 0.889758 → 0.889576 | -0.000181 | -0.001085 to +0.000860 | 1.029966 → 1.029418 | -0.000549 |
| 9570 → 9569 | 9592 | 0.888280 → 0.889754 | +0.001474 | +0.001022 to +0.002409 | 1.021369 → 1.028686 | +0.007317 |
| 9605 → 9606 | 9630 | 0.888481 → 0.888279 | -0.000202 | -0.000690 to +0.000189 | 1.013796 → 1.027652 | +0.013856 |
| 9632 → 9631 | 9636 | 0.887916 → 0.889015 | +0.001099 | -0.000154 to +0.001510 | 1.012142 → 1.012268 | +0.000126 |
| 9609 → 9610 | 9633 | 0.889433 → 0.889839 | +0.000405 | +0.000053 to +0.000570 | 1.019400 → 1.014068 | -0.005332 |
| 9650 → 9649 | 9671 | 0.888458 → 0.889659 | +0.001202 | +0.000426 to +0.001740 | 1.017859 → 1.012414 | -0.005445 |

Deltas use each trial’s own control at update 400. The same four targets and five evaluation seeds recur across checkpoints. The selection range shows how the mean difference changes when each evaluator seed is omitted in turn. The timing blocks and evaluation seeds share one training seed. These results cannot establish equivalence or combined gains.

For **Retain 16**, control selection differed between orders by 0.001478 and trial selection by 0.000178. The corresponding absolute RMSD differences were 0.008598 and 0.000732.

For **Reuse**, control selection differed between orders by 0.000566 and trial selection by 0.000736. The corresponding absolute RMSD differences were 0.001654 and 0.015384.

For **Freeze**, control selection differed between orders by 0.000976 and trial selection by 0.000179. The corresponding absolute RMSD differences were 0.001541 and 0.001654.
