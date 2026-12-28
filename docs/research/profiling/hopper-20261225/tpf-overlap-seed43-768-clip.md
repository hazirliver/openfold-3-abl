# Attention and multiplication with concurrent compilation at 768 tokens · gradient clipping

[10085 → 10086](tpf-overlap-seed43-768-pair.json) clipped 1 → 5 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,595 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Seed 42 | Seed 43 |
|---|---:|---:|
| Clipping disagreements | 6 | 4 |
| Mean loss per update | 0.002774 | 0.002803 |
| Norm before clipping | 0.195932 | 0.164879 |
| Norm excluding largest difference | 0.168920 | 0.150759 |
| Norm capped at 10 | 0.163522 | 0.135492 |
| Contribution to capped mean from disagreements | 0.028025 | 0.016618 |
| Norm when neither arm clipped | 0.136093 | 0.119247 |
| Loss when neither arm clipped | 0.005213 | 0.004608 |

Each column compares the two arms on one training seed. The [first comparison](tpf-overlap-768-clip.md) used a different parent and schedule. Its historical control range applies only to that schedule. Scalar norms alone cannot establish equivalent gradients or quality.

The installed control (10085) ran first on seed 43 without custom builds or hooks. Only the trial (10086) built both extension pairs and installed the attention and multiplication hooks. The order was reversed on seed 42.

Two earlier controls used the same seed, parent 9662 and standard optimizer. Across 1,600 draws each, [9729](tpf-tri-seed43-768-pair.json) clipped 5 draws and [9783](group-index-batch-768-seed43-pair.json) clipped 6 draws. Their instrumentation differed. The counts alone cannot identify shared clipping positions across comparisons.
