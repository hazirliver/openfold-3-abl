# Ordered FP32 additions at seed 43 · gradient clipping

[Original 9939 → fused 9940](stack-seed43-plain-adds-768-pair.json) compares 1,600 matched draws. The original job clipped 6 draws and the fused job clipped 2. Both jobs used the standard optimizer. The comparison includes warmup and covers eight ranks across updates 201–400. A norm strictly above 10 counts as clipped.

Clipping decisions differed on **4** draws. Both jobs clipped the same 2 draws and left 1,594 draws unclipped.

| Measurement | Mean absolute difference | Maximum absolute difference |
|---|---:|---:|
| Loss per update | 0.002587 | 0.023892 |
| Loss per draw | 0.004714 | 0.196303 |
| Norm before clipping | 0.172897 | 35.786875 |
| Norm capped at 10 | 0.143502 | 9.236751 |

Capping the scalar norm measures the change in magnitude. It cannot establish gradient direction or checkpoint equivalence.
