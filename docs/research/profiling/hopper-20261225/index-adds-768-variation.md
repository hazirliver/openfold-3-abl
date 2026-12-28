# Clipping variation with batched indexing and ordered FP32 additions

[9726](group-index-batch-768-pair.json), [9873](group-index-batch-768-reverse-pair.json) and [9980](index-adds-768-pair.json) used original additions. 9981 used ordered FP32 fusion on the same eight H100s as 9980. All four used batched indexing, the standard optimizer, background delivery, training seed 42 and parent 8051. All 1,600 draws, 200 learning rates and eight final replay files matched.

| Measurement | Three control pairs | 9726 → 9981 | 9873 → 9981 | 9980 → 9981 |
|---|---:|---:|---:|---:|
| Clipping disagreements | 6–8 | 6 | 6 | 8 |
| Mean loss per update | 0.002317–0.002716 | 0.002697 | 0.002609 | 0.002512 |
| Norm before clipping | 0.196919–0.256091 | 0.257613 | 0.202463 | 0.226064 |
| Norm excluding largest difference | 0.166965–0.197161 | 0.198831 | 0.179517 | 0.203067 |
| Norm capped at 10 | 0.142111–0.160223 | 0.151037 | 0.149777 | 0.161370 |
| Contribution to capped mean from disagreements | 0.026715–0.036354 | 0.034493 | 0.029293 | 0.041383 |
| Norm when neither arm clipped | 0.115830–0.124491 | 0.116983 | 0.120937 | 0.120590 |
| Loss when neither arm clipped | 0.004378–0.004776 | 0.004638 | 0.004504 | 0.004436 |
| Loss per draw | 0.004425–0.004846 | 0.004653 | 0.004572 | 0.004522 |

A disagreement means exactly one norm exceeded 10. Other rows show mean absolute differences at matched positions in updates 201–400. The contribution from disagreements divides their summed capped gaps by 1,600. Update loss averages eight ranks before taking differences.

Among controls, 9726 → 9980 had the largest mean capped gap. Relative to that pair, the gap for 9980 → 9981 changed by +0.00115. The contribution from clipping disagreements changed by +0.00503 and the contribution from all remaining draws changed by -0.00388.

The [9980 → 9981 comparison](index-adds-768-clip.md) also shows earlier controls without batched indexing. The [six comparisons](index-adds-768-variation.json) reuse runs on one seed. The observed range gives context only. Scalar norms cannot establish gradient direction or checkpoint equivalence.
