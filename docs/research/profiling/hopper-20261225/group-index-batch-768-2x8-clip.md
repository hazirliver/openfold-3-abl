# Gradient clipping with batched indexing on two nodes

[9888 → 9889](group-index-batch-768-2x8-pair.json) matched 3,200 draws over 16 ranks and updates 201–400, including warmup. Both jobs used background delivery and the standard optimizer. A norm strictly above 10 counts as clipped.

| Run | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |
|---|---:|---:|---:|---:|---:|
| Control | [9888](group-index-batch-768-2x8-pair.json) | 10 | 100.496391 | 0.989467 | 0.938341 |
| Indexed | [9889](group-index-batch-768-2x8-pair.json) | 12 | 194.801178 | 1.096962 | 0.952440 |
| Earlier control | [9552](stack16-delivery-768.json) | 6 | 29.540113 | 0.938226 | 0.924857 |
| Earlier control | [9627](stack16-optimizer-768.json) | 13 | 122.387596 | 1.000401 | 0.940569 |

The earlier controls used the same seed, parent and draw schedule. They provide context for run variation. Their summaries cannot identify shared clipping positions.

The two new jobs disagreed on **16** draws. Each contribution below divides the sum of absolute differences in that group by all 3,200 draws.

| Clipped in | Draws | Norm contribution | Capped contribution |
|---|---:|---:|---:|
| Neither | 3181 | 0.143970 | 0.143970 |
| Control only | 7 | 0.063618 | 0.016328 |
| Indexed only | 9 | 0.159830 | 0.023580 |
| Both | 3 | 0.004437 | 0.000000 |

Mean absolute norm difference **0.371855** before clipping and **0.183877** after capping each scalar at 10. The mean absolute loss gap across the 200 update means was 0.002236. Scalar norms cannot establish gradient direction or checkpoint equivalence.
