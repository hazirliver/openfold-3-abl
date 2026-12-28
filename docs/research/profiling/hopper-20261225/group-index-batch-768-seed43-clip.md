# Batch index checks at 768 tokens · gradient clipping

[9783 → 9784](group-index-batch-768-seed43-pair.json) clipped 6 → 5 of 1,600 draws across all 200 updates. The two runs shared 2 clipped and 1,591 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Seed 42 | Seed 43 |
|---|---:|---:|
| Clipping disagreements | 6 | 7 |
| Mean loss per update | 0.002725 | 0.002688 |
| Norm before clipping | 0.223705 | 0.240067 |
| Norm excluding largest difference | 0.181996 | 0.197036 |
| Norm capped at 10 | 0.155272 | 0.181213 |
| Contribution to capped mean from disagreements | 0.028724 | 0.034855 |
| Norm when neither arm clipped | 0.127104 | 0.147186 |
| Loss when neither arm clipped | 0.004706 | 0.004842 |

Each column compares the two arms on one training seed. The [first comparison](group-index-batch-768-clip.md) used a different parent and schedule. Its historical control range applies only to that schedule. Scalar norms alone cannot establish equivalent gradients or quality.
