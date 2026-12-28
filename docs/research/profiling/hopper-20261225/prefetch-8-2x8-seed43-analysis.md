## prefetch-8 · cuEq dispatch · 2×8 H100 · 384 tokens · 1 matched round

Training seed 43.

Only the candidate uses ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.5363 | 646.0 | 185.6 | 1722.1 | 24.69 | 362.6 | 86.2% | 1324.8 |
| cuEq | 1 | 7.9044 | 697.6 | 179.7 | 1602.4 | 24.71 | 260.5 | 81.6% | 1160.4 |
| prefetch-8 | 1 | 5.8237 | 946.8 | 142.6 | 1190.9 | 24.71 | 311.2 | 77.1% | 807.8 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.3573× | 1.3456× | +2.0806 | +411.6 | +0.000 |
| Native | 1 | 1.4658× | 1.4461× | +2.7125 | +531.2 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 6.998 | 14.624 | 1.229657 | 0.000000 | 0.000000 | 1.045979 |
| prefetch-8 | 1 | 5.094 | 11.662 | 1.229869 | 0.002179 | 0.018512 | 1.065462 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 510.6 | 545.0 | 6,824 / 11,343 | 59.7% | 11.7% |
| prefetch-8 | 1 | 518.1 | 556.4 | 4,062 / 8,355 | 33.8% | 23.1% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 37.2% | 72.9% | 0.0% | 0.0% |
| prefetch-8 | 1 | 700 | 44.5% | 74.0% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 260.6 | 0.0%–0.0% | 2.006 | 0 / 11,327 | 0 / 2,880 | 60.8% |
| prefetch-8 | 1 | 310.2 | 0.0%–0.0% | 2.006 | 0 / 8,339 | 0 / 2,880 | 61.3% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888936 | 0.889305 | +0.000369 |
| dockq_protein_protein_w | 1 | 0.947312 | 0.945998 | -0.001314 |
| gdt_ts | 4 | 0.913968 | 0.913946 | -0.000023 |
| lddt_inter_protein_ligand | 1 | 0.860528 | 0.862440 | +0.001912 |
| lddt_inter_protein_protein | 1 | 0.950385 | 0.950789 | +0.000404 |
| lddt_intra_complex | 3 | 0.944544 | 0.945228 | +0.000684 |
| lddt_intra_dna | 1 | 0.768284 | 0.764810 | -0.003474 |
| lddt_intra_protein | 1 | 0.982184 | 0.983619 | +0.001435 |
| lddt_intra_rna | 1 | 0.956611 | 0.957497 | +0.000885 |
| rasa | 1 | 0.547931 | 0.545264 | -0.002667 |
| rmsd | 4 | 1.020864 | 1.017233 | -0.003630 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | prefetch-8 | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.884596 | 0.887144 | +0.002548 |
| 1 | 0.882049 | 0.882454 | +0.000405 |
| 2 | 0.893022 | 0.892664 | -0.000359 |
| 3 | 0.887436 | 0.886502 | -0.000934 |
| 4 | 0.897577 | 0.897761 | +0.000184 |
| Mean | 0.888936 | 0.889305 | +0.000369 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.002823 | +0.000112 | -0.000262 | -0.000125 |
| 1 | -0.000373 | +0.000515 | +0.000001 | +0.000262 |
| 2 | -0.000292 | +0.000190 | -0.000218 | -0.000038 |
| 3 | -0.000167 | -0.000054 | -0.000409 | -0.000304 |
| 4 | +0.000308 | +0.000123 | +0.000021 | -0.000268 |
| Mean | +0.000460 | +0.000177 | -0.000174 | -0.000094 |
