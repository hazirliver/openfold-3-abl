# Checkpoint quality at 768 tokens

Each 1×8 run continued from step 200 to 400 with training seed 42 and prefetch depth 8. Five paired evaluation seeds reuse each checkpoint on four targets with five rollouts. They measure evaluation variability. All runs share one training seed.

| Training path | Job | Selection ↑ | RMSD ↓ | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Synchronous compiled control | 9310 | 0.888559 | 1.013264 | 0.886140 | 0.885555 | 0.892286 | 0.885840 | 0.892973 |
| Synchronous compiled control | 9344 | 0.890046 | 1.008139 | 0.887802 | 0.890719 | 0.892950 | 0.885563 | 0.893194 |
| Synchronous compiled control | 9357 | 0.888343 | 1.005851 | 0.887591 | 0.882643 | 0.892907 | 0.886073 | 0.892501 |
| Synchronous compiled control | 9409 | 0.890128 | 1.007537 | 0.889758 | 0.887701 | 0.893404 | 0.886910 | 0.892866 |
| Synchronous compiled control | 9421 | 0.888691 | 1.001348 | 0.885402 | 0.881133 | 0.897925 | 0.886161 | 0.892832 |
| Synchronous compiled control | 9472 | 0.888726 | 1.016712 | 0.889278 | 0.885195 | 0.892430 | 0.885318 | 0.891410 |
| Synchronous batched optimizer | 9343 | 0.887949 | 1.022589 | 0.887785 | 0.883494 | 0.892398 | 0.886291 | 0.889778 |
| Synchronous batched optimizer | 9389 | 0.889894 | 1.009495 | 0.888403 | 0.885305 | 0.897316 | 0.885998 | 0.892447 |
| Background delivery | 9358 | 0.888612 | 1.010740 | 0.888775 | 0.882759 | 0.892592 | 0.886055 | 0.892880 |
| Background delivery | 9459 | 0.888496 | 0.999776 | 0.885226 | 0.885631 | 0.892385 | 0.886266 | 0.892974 |
| Background delivery | 9490 | 0.887949 | 1.020928 | 0.884846 | 0.883221 | 0.892986 | 0.886900 | 0.891791 |
| Background delivery | 9518 | 0.889542 | 1.026159 | 0.887090 | 0.890400 | 0.892356 | 0.885532 | 0.892334 |
| Background delivery | 9543 | 0.887739 | 1.009462 | 0.886044 | 0.885495 | 0.893225 | 0.885402 | 0.888527 |
| Background delivery | 9573 | 0.888606 | 1.017114 | 0.885545 | 0.885580 | 0.893464 | 0.885615 | 0.892824 |
| Background delivery | 9691 | 0.887181 | 1.018897 | 0.885672 | 0.882473 | 0.892765 | 0.885673 | 0.889322 |
| Background delivery | 9700 | 0.889619 | 1.002012 | 0.885799 | 0.890296 | 0.892518 | 0.887137 | 0.892347 |
| Background delivery | 9714 | 0.887228 | 1.019045 | 0.884950 | 0.882343 | 0.892329 | 0.885964 | 0.890552 |
| Background delivery | 9725 | 0.887979 | 1.014247 | 0.885876 | 0.883441 | 0.892955 | 0.885679 | 0.891946 |
| Background delivery | 9812 | 0.888852 | 1.006081 | 0.885322 | 0.887179 | 0.892843 | 0.887120 | 0.891798 |
| Background delivery with batched optimizer | 9390 | 0.889411 | 0.997690 | 0.888999 | 0.885978 | 0.893144 | 0.886813 | 0.892123 |
| Background delivery with batched optimizer | 9491 | 0.888759 | 1.008114 | 0.886469 | 0.885884 | 0.892544 | 0.885556 | 0.893343 |
| Background delivery with batched optimizer | 9588 | 0.888526 | 1.012404 | 0.886034 | 0.885708 | 0.893945 | 0.885696 | 0.891248 |
| Batched matrix packing | 9410 | 0.889261 | 1.011976 | 0.885941 | 0.886784 | 0.897928 | 0.886372 | 0.889280 |
| Residual fusion | 9422 | 0.888618 | 1.018057 | 0.885216 | 0.887663 | 0.892248 | 0.886237 | 0.891726 |
| Ordered indexing with delivery | 9460 | 0.873873 | 1.211341 | 0.887899 | 0.885171 | 0.897067 | 0.887472 | 0.811754 |
| BF16 gate fusion | 9473 | 0.888567 | 1.012823 | 0.886056 | 0.886120 | 0.891890 | 0.886499 | 0.892271 |
| Ordered attention additions with delivery | 9519 | 0.888534 | 1.008015 | 0.885803 | 0.889957 | 0.892349 | 0.882303 | 0.892257 |
| Head-major stores with delivery | 9544 | 0.889033 | 1.016571 | 0.885827 | 0.884287 | 0.893129 | 0.885549 | 0.896374 |
| Joint attention tiles with delivery | 9574 | 0.889728 | 0.997263 | 0.886740 | 0.885860 | 0.897335 | 0.886649 | 0.892055 |
| Ordered additions with delivery and batched optimizer | 9589 | 0.888077 | 1.010630 | 0.885337 | 0.882385 | 0.892418 | 0.887403 | 0.892840 |
| Ordered additions with delivery and batched optimizer | 9625 | 0.886443 | 1.010802 | 0.885535 | 0.883176 | 0.893175 | 0.878512 | 0.891819 |
| Strided softmax over ordered additions with batched optimizer | 9626 | 0.888807 | 1.006558 | 0.889845 | 0.882077 | 0.893412 | 0.886115 | 0.892585 |
| Share checkpoint storage | 9692 | 0.888767 | 1.012432 | 0.886170 | 0.889642 | 0.893038 | 0.881657 | 0.893327 |
| Mixed bias normalization | 9701 | 0.888785 | 1.016462 | 0.885033 | 0.890805 | 0.892791 | 0.882541 | 0.892753 |
| Triangle projections | 9715 | 0.888810 | 0.995279 | 0.885181 | 0.886810 | 0.893187 | 0.886932 | 0.891941 |
| Batch index checks | 9726 | 0.889851 | 0.997852 | 0.885915 | 0.890104 | 0.893185 | 0.887220 | 0.892832 |
| Attention and multiplication | 9811 | 0.888847 | 1.019516 | 0.888552 | 0.890205 | 0.892469 | 0.880457 | 0.892551 |

Synchronous compiled control (6 jobs) spans 0.001785 in mean selection and 0.015364 in mean RMSD. Synchronous batched optimizer (2 jobs) spans 0.001944 in mean selection and 0.013095 in mean RMSD. Background delivery (11 jobs) spans 0.002438 in mean selection and 0.026383 in mean RMSD. Background delivery with batched optimizer (3 jobs) spans 0.000885 in mean selection and 0.014714 in mean RMSD. Ordered additions with delivery and batched optimizer (2 jobs) spans 0.001633 in mean selection and 0.000172 in mean RMSD.

Seed columns show weighted selection. Deltas subtract the left job from the right using unrounded scores. Each treatment uses its own fresh control.

| Comparison | Jobs | Δ selection | Δ RMSD | Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ seed 3 | Δ seed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compiled control repeat across screens | 9310 → 9344 | +0.001487 | -0.005125 | +0.001662 | +0.005164 | +0.000664 | -0.000277 | +0.000222 |
| Batched optimizer | 9344 → 9343 | -0.002096 | +0.014450 | -0.000017 | -0.007225 | -0.000552 | +0.000728 | -0.003416 |
| Background delivery | 9357 → 9358 | +0.000269 | +0.004888 | +0.001184 | +0.000116 | -0.000316 | -0.000018 | +0.000379 |
| Delivery with batched optimizer | 9389 → 9390 | -0.000482 | -0.011805 | +0.000596 | +0.000674 | -0.004172 | +0.000815 | -0.000324 |
| Batched matrix packing | 9409 → 9410 | -0.000867 | +0.004439 | -0.003817 | -0.000917 | +0.004524 | -0.000538 | -0.003586 |
| Residual fusion | 9421 → 9422 | -0.000072 | +0.016708 | -0.000185 | +0.006531 | -0.005678 | +0.000076 | -0.001106 |
| Ordered indexing with delivery | 9459 → 9460 | -0.014624 | +0.211565 | +0.002673 | -0.000460 | +0.004682 | +0.001206 | -0.081220 |
| BF16 gate fusion | 9472 → 9473 | -0.000159 | -0.003889 | -0.003222 | +0.000924 | -0.000540 | +0.001181 | +0.000861 |
| Batched optimizer with delivery | 9490 → 9491 | +0.000810 | -0.012813 | +0.001623 | +0.002662 | -0.000442 | -0.001344 | +0.001552 |
| Ordered attention additions with delivery | 9518 → 9519 | -0.001008 | -0.018144 | -0.001287 | -0.000443 | -0.000007 | -0.003229 | -0.000076 |
| Head-major stores with delivery | 9543 → 9544 | +0.001295 | +0.007108 | -0.000217 | -0.001208 | -0.000095 | +0.000147 | +0.007847 |
| Joint attention tiles with delivery | 9573 → 9574 | +0.001122 | -0.019851 | +0.001195 | +0.000281 | +0.003871 | +0.001034 | -0.000769 |
| Ordered additions with delivery and batched optimizer | 9588 → 9589 | -0.000450 | -0.001774 | -0.000696 | -0.003323 | -0.001527 | +0.001708 | +0.001591 |
| Strided softmax over ordered additions with batched optimizer | 9625 → 9626 | +0.002363 | -0.004244 | +0.004310 | -0.001100 | +0.000236 | +0.007603 | +0.000766 |
| Share checkpoint storage | 9691 → 9692 | +0.001586 | -0.006465 | +0.000498 | +0.007169 | +0.000273 | -0.004016 | +0.004005 |
| Mixed bias normalization | 9700 → 9701 | -0.000835 | +0.014449 | -0.000765 | +0.000509 | +0.000274 | -0.004596 | +0.000406 |
| Triangle projections | 9714 → 9715 | +0.001582 | -0.023766 | +0.000231 | +0.004467 | +0.000858 | +0.000968 | +0.001388 |
| Batch index checks | 9725 → 9726 | +0.001872 | -0.016395 | +0.000040 | +0.006663 | +0.000230 | +0.001541 | +0.000886 |
| Attention and multiplication | 9812 → 9811 | -0.000006 | +0.013434 | +0.003231 | +0.003025 | -0.000374 | -0.006663 | +0.000753 |

9310 and 9344 share compiled dispatch and ordered inputs. Instrumentation and placement differ. These descriptive comparisons cannot establish equivalence.

Evaluation jobs 9314, 9347, 9470, 9481, 9521, 9546, 9572, 9593, 9623, 9624, 9664, 9717, 9719, 9728, 9731, 9835. The two collected suites were rechecked against score files. Additional panels use aggregate exports with mean RMSD only.
