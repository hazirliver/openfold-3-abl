# Checkpoint quality at 384 tokens on one host

All 30 checkpoints come from 1×8 runs with prefetch depth 12, training seed 42 and updates 201–400. Each checkpoint was evaluated on four targets with five rollouts and the same five evaluation seeds. The evaluation seeds measure variation within each checkpoint.

## Paired changes

Each row subtracts its own control from the trial before rounding. First job identifies which arm ran first. Higher weighted selection and lower RMSD are better. Seed columns show selection changes.

| Change | Control → trial | First job | Δ selection | Δ RMSD | Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ seed 3 | Δ seed 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wide decoder | 9336 → 9337 | 9336 | -0.000122 | -0.005128 | +0.000206 | +0.000793 | -0.000511 | +0.000219 | -0.001318 |
| Wide decoder | 9339 → 9338 | 9338 | +0.000394 | +0.014645 | -0.001430 | +0.000417 | +0.001254 | +0.001964 | -0.000235 |
| Wide decoder | 9340 → 9341 | 9340 | -0.000909 | +0.011139 | -0.003597 | -0.001302 | +0.001261 | -0.000220 | -0.000686 |
| Background delivery | 9360 → 9361 | 9360 | -0.000065 | +0.012456 | -0.001451 | -0.000466 | +0.000141 | +0.001524 | -0.000073 |
| Background delivery | 9412 → 9411 | 9411 | -0.001091 | -0.000605 | +0.003250 | -0.004458 | -0.004496 | +0.000581 | -0.000332 |
| Indexing with delivery | 9437 → 9438 | 9437 | -0.001303 | +0.006448 | -0.004990 | -0.000453 | -0.000146 | +0.000275 | -0.001200 |
| Indexing with delivery | 9465 → 9464 | 9464 | +0.001503 | -0.002828 | +0.003648 | +0.002764 | +0.003943 | -0.000093 | -0.002747 |
| Retention, synchronous | 9418 → 9419 | 9418 | -0.001001 | -0.006805 | -0.000623 | -0.000817 | -0.001584 | +0.001914 | -0.003895 |
| Retention with delivery | 9455 → 9456 | 9455 | -0.001251 | -0.007985 | -0.002559 | +0.002321 | -0.004187 | +0.003893 | -0.005725 |
| Retention with delivery | 9487 → 9486 | 9486 | +0.000551 | -0.014436 | -0.000234 | +0.002319 | +0.000572 | +0.000193 | -0.000095 |
| Scheduled GC, traced | 9457 → 9458 | 9457 | +0.002949 | -0.000472 | +0.005329 | +0.005715 | +0.003626 | +0.000239 | -0.000167 |
| Scheduled GC, clean | 9483 → 9482 | 9482 | -0.000174 | +0.004038 | -0.001003 | -0.002773 | +0.000196 | +0.000521 | +0.002189 |
| Scheduled GC, clean | 9522 → 9523 | 9522 | +0.000791 | +0.018045 | -0.000063 | -0.001581 | -0.000875 | +0.010076 | -0.003604 |
| Retention with scheduled GC | 9527 → 9528 | 9527 | -0.000181 | -0.000549 | -0.000274 | -0.004346 | +0.003431 | -0.000146 | +0.000428 |
| Retention with scheduled GC | 9570 → 9569 | 9569 | +0.001474 | +0.007317 | +0.003158 | +0.002366 | +0.000828 | -0.002264 | +0.003284 |

Retention keeps the last 16 blocks. Both garbage collection (GC) arms use background delivery, automatic collection and common drains at updates 220 and 400. The scheduled arm adds a full collection every 12 updates in between. The traced runs include observer callbacks. The clean runs omit them. Both 9527 and 9528 use background delivery and scheduled GC. Only 9528 retains the last 16 blocks. Jobs 9569 and 9570 use background delivery and scheduled GC. The retained arm ran first in 9569.

## Repeated training paths

Spans are maximum minus minimum. The first two compare checkpoint means. The fixed-seed column takes the largest selection span across checkpoints holding one evaluation seed constant. The last column gives the range of within-checkpoint selection spans across the five seeds.

| Path | Jobs | Selection span | RMSD span | Largest fixed-seed span | Within-checkpoint spans |
|---|---:|---:|---:|---:|---:|
| Bounded reader | 3 | 0.001349 | 0.006753 | 0.003575 | 0.007714–0.010401 |
| Wide, synchronous | 6 | 0.003019 | 0.018031 | 0.008814 | 0.006984–0.012551 |
| Wide, background delivery | 6 | 0.002655 | 0.010949 | 0.008208 | 0.007711–0.014402 |
| Indexed with delivery | 2 | 0.000152 | 0.007718 | 0.005277 | 0.006846–0.012149 |
| Retained with delivery | 2 | 0.000175 | 0.002092 | 0.003378 | 0.007894–0.008167 |
| Clean GC control | 2 | 0.000360 | 0.004869 | 0.006525 | 0.007723–0.017690 |
| Clean GC scheduled | 2 | 0.001325 | 0.009138 | 0.003030 | 0.007166–0.009984 |
| Retention control with scheduled GC | 2 | 0.001478 | 0.008598 | 0.005219 | 0.005928–0.009863 |
| Retained with scheduled GC | 2 | 0.000178 | 0.000732 | 0.003620 | 0.010539–0.013437 |

Across the two indexing pairs, control selection changed by -0.002655 (9437 to 9465) and indexed selection by +0.000152 (9438 to 9464). Plain delivery runs span multiple comparisons. Placement, order and instrumentation can vary. These spans cannot establish equivalence.

## Checkpoint scores

| Training path | Job | Selection ↑ | RMSD ↓ | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bounded reader | 9336 | 0.889168 | 1.013950 | 0.889232 | 0.885492 | 0.892987 | 0.885274 | 0.892852 |
| Bounded reader | 9339 | 0.887819 | 1.012207 | 0.886628 | 0.882497 | 0.892300 | 0.885419 | 0.892250 |
| Bounded reader | 9340 | 0.888049 | 1.007196 | 0.888880 | 0.881918 | 0.891307 | 0.885822 | 0.892318 |
| Wide, synchronous | 9337 | 0.889045 | 1.008822 | 0.889438 | 0.886286 | 0.892476 | 0.885492 | 0.891534 |
| Wide, synchronous | 9338 | 0.888213 | 1.026853 | 0.885198 | 0.882914 | 0.893554 | 0.887382 | 0.892015 |
| Wide, synchronous | 9341 | 0.887140 | 1.018335 | 0.885283 | 0.880615 | 0.892569 | 0.885602 | 0.891632 |
| Wide, synchronous | 9360 | 0.889479 | 1.015414 | 0.887652 | 0.884850 | 0.897401 | 0.885494 | 0.892000 |
| Wide, synchronous | 9412 | 0.890159 | 1.021996 | 0.886828 | 0.889430 | 0.897179 | 0.884715 | 0.892644 |
| Wide, synchronous | 9418 | 0.889582 | 1.025883 | 0.886685 | 0.886315 | 0.893209 | 0.885427 | 0.896272 |
| Wide, background delivery | 9361 | 0.889414 | 1.027870 | 0.886201 | 0.884384 | 0.897542 | 0.887018 | 0.891927 |
| Wide, background delivery | 9411 | 0.889068 | 1.021391 | 0.890078 | 0.884972 | 0.892683 | 0.885295 | 0.892312 |
| Wide, background delivery | 9437 | 0.890215 | 1.017522 | 0.893503 | 0.885520 | 0.891856 | 0.887081 | 0.893114 |
| Wide, background delivery | 9465 | 0.887560 | 1.019081 | 0.885295 | 0.882072 | 0.893044 | 0.885239 | 0.892151 |
| Wide, background delivery | 9455 | 0.889991 | 1.024113 | 0.889209 | 0.882861 | 0.897263 | 0.884980 | 0.895640 |
| Wide, background delivery | 9487 | 0.888363 | 1.028471 | 0.889744 | 0.882552 | 0.892466 | 0.885302 | 0.891750 |
| Indexed with delivery | 9438 | 0.888912 | 1.023970 | 0.888513 | 0.885067 | 0.891710 | 0.887355 | 0.891914 |
| Indexed with delivery | 9464 | 0.889063 | 1.016252 | 0.888943 | 0.884837 | 0.896986 | 0.885146 | 0.889403 |
| Retained, synchronous | 9419 | 0.888581 | 1.019078 | 0.886063 | 0.885498 | 0.891625 | 0.887341 | 0.892377 |
| Retained with delivery | 9456 | 0.888739 | 1.016128 | 0.886650 | 0.885182 | 0.893075 | 0.888873 | 0.889915 |
| Retained with delivery | 9486 | 0.888914 | 1.014035 | 0.889510 | 0.884871 | 0.893038 | 0.885496 | 0.891655 |
| Traced GC control | 9457 | 0.888861 | 1.011746 | 0.888108 | 0.886703 | 0.893455 | 0.885075 | 0.890963 |
| Traced GC scheduled | 9458 | 0.891809 | 1.011274 | 0.893437 | 0.892418 | 0.897080 | 0.885315 | 0.890796 |
| Clean GC control | 9483 | 0.888341 | 1.020500 | 0.890755 | 0.885076 | 0.892091 | 0.884368 | 0.889414 |
| Clean GC control | 9522 | 0.888701 | 1.015631 | 0.889868 | 0.886901 | 0.893361 | 0.877843 | 0.895533 |
| Clean GC scheduled | 9482 | 0.888167 | 1.024538 | 0.889752 | 0.882303 | 0.892287 | 0.884889 | 0.891603 |
| Clean GC scheduled | 9523 | 0.889492 | 1.033675 | 0.889804 | 0.885320 | 0.892486 | 0.887919 | 0.891929 |
| Retention control with scheduled GC | 9527 | 0.889758 | 1.029966 | 0.889958 | 0.887333 | 0.892993 | 0.887065 | 0.891439 |
| Retention control with scheduled GC | 9570 | 0.888280 | 1.021369 | 0.888198 | 0.882115 | 0.891977 | 0.887376 | 0.891735 |
| Retained with scheduled GC | 9528 | 0.889576 | 1.029418 | 0.889684 | 0.882987 | 0.896425 | 0.886919 | 0.891867 |
| Retained with scheduled GC | 9569 | 0.889754 | 1.028686 | 0.891356 | 0.884481 | 0.892805 | 0.885112 | 0.895019 |

Evaluation jobs 9391, 9439, 9484, 9476, 9514, 9479, 9511, 9547, 9554, 9592. The public exports provide mean RMSD only. The original wide decoder export identifies the one-host 384-token runs by job number.
