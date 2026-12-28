# Gradient clipping with ordered FP32 additions on two nodes

The [timing pair](stack16-adds-768-pair.json) ran fused job 9954 first, then original job 9955. Both used the standard optimizer and background delivery. The comparison covers 3,200 matched draws across 16 ranks and updates 201–400, including warmup. Norms strictly above 10 count as clipped.

| Role | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |
|---|---:|---:|---:|---:|---:|
| Original | 9955 | 7 | 76.240669 | 0.984539 | 0.927290 |
| Fused | 9954 | 7 | 86.223289 | 1.010618 | 0.936469 |

Clipping decisions differed on **12** draws. Each contribution divides the sum of absolute differences in that group by all 3,200 draws.

| Clipped in | Draws | Norm contribution | Capped contribution |
|---|---:|---:|---:|
| Neither | 3187 | 0.135887 | 0.135887 |
| Original only | 6 | 0.069667 | 0.012461 |
| Fused only | 6 | 0.087331 | 0.013201 |
| Both | 1 | 0.000025 | 0.000000 |

Mean absolute norm difference **0.292909** before clipping and **0.161549** after capping each scalar at 10. The mean absolute loss difference was 0.004570 per draw and 0.001989 across the 200 update means. Scalar norms cannot establish gradient direction or checkpoint equivalence.
