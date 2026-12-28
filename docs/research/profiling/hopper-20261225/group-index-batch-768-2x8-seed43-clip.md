# Gradient clipping with batched indexing on two nodes, seed 43

The [timing pair](group-index-batch-768-2x8-seed43-pair.json) ran indexed job 9892 first, then control 9893. The comparison covers all 3,200 matched draws on 16 ranks across updates 201–400, including warmup. Both jobs used background delivery and the standard optimizer. Norms strictly above 10 count as clipped.

| Role | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |
|---|---:|---:|---:|---:|---:|
| Control | 9893 | 4 | 41.642632 | 0.953370 | 0.930823 |
| Indexed | 9892 | 9 | 35.452110 | 0.973019 | 0.947260 |

Clipping decisions differed on **9** draws. The table shows each group's contribution to the mean absolute difference across all 3,200 draws.

| Clipped in | Draws | Norm contribution | Capped contribution |
|---|---:|---:|---:|
| Neither | 3189 | 0.140812 | 0.140812 |
| Control only | 2 | 0.020622 | 0.003327 |
| Indexed only | 7 | 0.029641 | 0.012587 |
| Both | 2 | 0.003454 | 0.000000 |

The mean absolute norm gap was **0.194528** before clipping and **0.156726** after capping the scalar norms at 10. The mean absolute loss gap was 0.005012 per draw and 0.002279 across update means. Scalar norms cannot establish gradient direction or checkpoint equivalence.
