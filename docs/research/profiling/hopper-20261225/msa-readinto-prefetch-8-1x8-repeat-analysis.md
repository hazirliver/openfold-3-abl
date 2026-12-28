## msa-readinto · cuEq dispatch · 1×8 H100 · 384 tokens · 3 matched rounds

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8149 | 402.9 | 151.3 | 1378.0 | 24.18 | 421.5 | 83.6% | 1025.5 |
| Native | 2 | 6.8388 | 401.5 | 150.4 | 1381.4 | 24.18 | 417.9 | 83.6% | 1029.4 |
| Native | 3 | 6.8486 | 401.0 | 151.3 | 1384.0 | 24.18 | 420.0 | 84.1% | 1036.9 |
| cuEq | 1 | 5.2201 | 526.0 | 117.2 | 1056.7 | 24.20 | 336.1 | 73.6% | 691.9 |
| cuEq | 2 | 5.1693 | 531.2 | 117.9 | 1048.4 | 24.20 | 335.1 | 73.9% | 687.6 |
| cuEq | 3 | 5.2492 | 523.1 | 118.1 | 1062.9 | 24.20 | 332.0 | 73.9% | 698.3 |
| msa-readinto | 1 | 4.8529 | 565.8 | 115.7 | 989.3 | 24.20 | 349.0 | 73.5% | 642.3 |
| msa-readinto | 2 | 4.8779 | 562.9 | 116.4 | 994.4 | 24.20 | 348.2 | 73.7% | 647.4 |
| msa-readinto | 3 | 4.8605 | 565.0 | 116.4 | 991.3 | 24.20 | 350.7 | 72.8% | 636.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0757× | 1.0682× | +0.3672 | +67.5 | +0.000 |
| cuEq | 2 | 1.0597× | 1.0543× | +0.2914 | +54.0 | +0.000 |
| cuEq | 3 | 1.0800× | 1.0723× | +0.3887 | +71.7 | +0.000 |
| cuEq | Median | 1.0757× | 1.0682× | +0.3672 | +67.5 | +0.000 |
| Native | 1 | 1.4043× | 1.3929× | +1.9620 | +388.7 | +0.018 |
| Native | 2 | 1.4020× | 1.3892× | +1.9609 | +387.0 | +0.018 |
| Native | 3 | 1.4090× | 1.3962× | +1.9881 | +392.7 | +0.018 |
| Native | Median | 1.4043× | 1.3929× | +1.9620 | +388.7 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.792 | 8.402 | 1.244234 | 0.000000 | 0.000000 | 1.191709 |
| msa-readinto | 1 | 4.738 | 6.004 | 1.243725 | 0.003486 | 0.035571 | 1.089701 |
| cuEq | 2 | 4.812 | 8.301 | 1.243769 | 0.000000 | 0.000000 | 1.330203 |
| msa-readinto | 2 | 4.761 | 6.044 | 1.244582 | 0.003532 | 0.064648 | 1.106097 |
| cuEq | 3 | 4.871 | 8.770 | 1.244102 | 0.000000 | 0.000000 | 1.123110 |
| msa-readinto | 3 | 4.727 | 6.000 | 1.244264 | 0.004210 | 0.083413 | 1.101694 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 530.8 | 564.8 | 1,559 / 3,744 | 20.5% | 34.1% |
| msa-readinto | 1 | 529.3 | 568.8 | 1,326 / 3,480 | 9.9% | 36.4% |
| cuEq | 2 | 528.1 | 564.2 | 1,567 / 3,711 | 20.3% | 29.8% |
| msa-readinto | 2 | 531.4 | 563.6 | 1,424 / 3,504 | 9.1% | 36.8% |
| cuEq | 3 | 527.1 | 559.9 | 1,556 / 3,768 | 20.9% | 30.6% |
| msa-readinto | 3 | 528.4 | 558.8 | 1,361 / 3,488 | 9.9% | 36.5% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 48.0% | 75.8% | 0.0% | 0.0% |
| msa-readinto | 1 | 700 | 49.9% | 75.6% | 0.0% | 0.0% |
| cuEq | 2 | 700 | 47.9% | 75.4% | 0.0% | 0.0% |
| msa-readinto | 2 | 700 | 49.7% | 75.9% | 0.0% | 0.0% |
| cuEq | 3 | 700 | 47.4% | 75.3% | 0.0% | 0.0% |
| msa-readinto | 3 | 700 | 50.1% | 75.5% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 334.0 | 0.0%–0.0% | 2.006 | 0 / 3,736 | 0 / 1,440 | 63.5% |
| msa-readinto | 1 | 349.3 | 0.0%–0.0% | 2.007 | 0 / 3,472 | 0 / 1,440 | 61.9% |
| cuEq | 2 | 336.0 | 0.0%–0.0% | 2.007 | 0 / 3,703 | 0 / 1,440 | 64.2% |
| msa-readinto | 2 | 348.1 | 0.0%–0.0% | 2.007 | 0 / 3,496 | 0 / 1,440 | 61.9% |
| cuEq | 3 | 332.7 | 0.0%–0.0% | 2.006 | 0 / 3,760 | 0 / 1,440 | 61.3% |
| msa-readinto | 3 | 348.7 | 0.0%–0.0% | 2.007 | 0 / 3,480 | 0 / 1,440 | 63.3% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888035 | 0.888112 | +0.000077 |
| dockq_protein_protein_w | 1 | 0.944440 | 0.945925 | +0.001485 |
| gdt_ts | 4 | 0.914309 | 0.912818 | -0.001491 |
| lddt_inter_protein_ligand | 1 | 0.864011 | 0.865216 | +0.001206 |
| lddt_inter_protein_protein | 1 | 0.947028 | 0.949234 | +0.002206 |
| lddt_intra_complex | 3 | 0.945086 | 0.944432 | -0.000654 |
| lddt_intra_dna | 1 | 0.766123 | 0.765235 | -0.000888 |
| lddt_intra_protein | 1 | 0.983451 | 0.982521 | -0.000930 |
| lddt_intra_rna | 1 | 0.957094 | 0.956124 | -0.000970 |
| rasa | 1 | 0.541514 | 0.540281 | -0.001233 |
| rmsd | 4 | 1.020280 | 1.024828 | +0.004548 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | msa-readinto | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.886724 | 0.886550 | -0.000174 |
| 1 | 0.882588 | 0.883129 | +0.000541 |
| 2 | 0.893232 | 0.893285 | +0.000053 |
| 3 | 0.885291 | 0.885739 | +0.000448 |
| 4 | 0.892341 | 0.891859 | -0.000482 |
| Mean | 0.888035 | 0.888112 | +0.000077 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000054 | -0.000196 | -0.000005 | +0.000081 |
| 1 | +0.001096 | -0.000303 | -0.000087 | -0.000165 |
| 2 | +0.000135 | -0.000194 | +0.000005 | +0.000107 |
| 3 | +0.000630 | -0.000117 | +0.000021 | -0.000086 |
| 4 | -0.000211 | -0.000161 | -0.000156 | +0.000047 |
| Mean | +0.000319 | -0.000194 | -0.000044 | -0.000003 |
