# Triangle projections at 768 tokens · gradient clipping

[9729 → 9730](tpf-tri-seed43-768-pair.json) clipped 5 → 3 of 1,600 draws across all 200 updates. The two runs shared 2 clipped and 1,594 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Seed 42 | Seed 43 |
|---|---:|---:|
| Clipping disagreements | 7 | 4 |
| Mean loss per update | 0.002584 | 0.002569 |
| Norm before clipping | 0.209156 | 0.346983 |
| Norm excluding largest difference | 0.194053 | 0.173135 |
| Norm capped at 10 | 0.184104 | 0.145956 |
| Contribution to capped mean from disagreements | 0.034803 | 0.022650 |
| Norm when neither arm clipped | 0.150051 | 0.123770 |
| Loss when neither arm clipped | 0.004820 | 0.004769 |

Each column compares the two arms on one training seed. The [first comparison](tpf-tri-768-clip.md) used a different parent and schedule. Its historical control range applies only to that schedule. Scalar norms alone cannot establish equivalent gradients or quality.
