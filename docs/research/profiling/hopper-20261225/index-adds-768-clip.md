# Gradient clipping with batched indexing and ordered FP32 additions

[Original 9980 → fused 9981](index-adds-768-pair.json) matched 1,600 draws on eight GPUs across updates 201–400, including warmup. Both used seed 42, the standard optimizer and background delivery.

Norms above 10 counted as clipped. The original job clipped 5 draws and the fused job clipped 3. Both clipped 0 of the same draws and left 1,592 unclipped.

| Measurement | Range between earlier controls | This pair |
|---|---:|---:|
| Clipping disagreements | 1–8 | 8 |
| Mean loss per update | 0.002330–0.003166 | 0.002512 |
| Norm before clipping | 0.140564–0.201976 | 0.226064 |
| Norm excluding largest difference | 0.134181–0.190608 | 0.203067 |
| Norm capped at 10 | 0.137759–0.177420 | 0.161370 |
| Contribution to capped mean from disagreements | 0.005583–0.040764 | 0.041383 |
| Norm when neither arm clipped | 0.129484–0.151019 | 0.120590 |
| Loss when neither arm clipped | 0.004566–0.005471 | 0.004436 |
| Loss per draw | 0.004587–0.005521 | 0.004522 |

After the count, rows give mean absolute differences. The contribution from disagreements divides their summed capped differences by 1,600. The [six earlier controls](stack-variation-768-joint.json) shared this schedule without batched indexing. Their 15 comparisons reuse runs. Scalar norms cannot establish gradient direction or checkpoint equivalence.
