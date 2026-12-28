# Attention and multiplication at 768 tokens · gradient clipping

[9836 → 9837](tpf-dual-seed43-768-pair.json) clipped 2 → 3 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,596 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Seed 42 | Seed 43 |
|---|---:|---:|
| Clipping disagreements | 5 | 3 |
| Mean loss per update | 0.002396 | 0.002782 |
| Norm before clipping | 0.182790 | 0.172816 |
| Norm excluding largest difference | 0.151712 | 0.156567 |
| Norm capped at 10 | 0.142879 | 0.154443 |
| Contribution to capped mean from disagreements | 0.025481 | 0.007962 |
| Norm when neither arm clipped | 0.117840 | 0.146849 |
| Loss when neither arm clipped | 0.004467 | 0.004748 |

Each column compares the two arms on one training seed. The [first comparison](tpf-dual-768-clip.md) used a different parent and schedule. Its historical control range applies only to that schedule. Scalar norms alone cannot establish equivalent gradients or quality.

The installed control (9836) ran first on seed 43 without custom builds or hooks. Only the trial (9837) built both extension pairs and installed the attention and multiplication hooks. The order was reversed on seed 42.

Two earlier controls used the same seed, parent 9662 and standard optimizer. Across 1,600 draws each, [9729](tpf-tri-seed43-768-pair.json) clipped 5 draws and [9783](group-index-batch-768-seed43-pair.json) clipped 6 draws. Their instrumentation differed. The counts alone cannot identify shared clipping positions across comparisons.
