## grad-loop · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7888 | 404.5 | 149.3 | 1371.3 | 24.18 | 414.3 | 84.3% | 1030.6 |
| cuEq | 1 | 5.1203 | 536.3 | 116.9 | 1038.5 | 24.20 | 331.9 | 75.2% | 693.5 |
| grad-loop | 1 | 5.0471 | 544.1 | 111.1 | 1019.5 | 24.20 | 335.7 | 76.7% | 696.5 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0145× | 1.0186× | +0.0733 | +19.0 | +0.000 |
| Native | 1 | 1.3451× | 1.3450× | +1.7417 | +351.7 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.705 | 8.272 | 1.244162 | 0.000000 | 0.000000 | 1.146976 |
| grad-loop | 1 | 4.540 | 9.445 | 1.243997 | 0.003415 | 0.050406 | 1.094037 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 522.6 | 553.1 | 1,604 / 3,672 | 19.0% | 26.2% |
| grad-loop | 1 | 521.1 | 555.9 | 1,677 / 3,616 | 23.0% | 25.3% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 47.4% | 74.7% | 0.0% | 0.0% |
| grad-loop | 1 | 700 | 48.0% | 74.4% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 332.3 | 0.0%–0.0% | 2.006 | 0 / 3,664 | 0 / 1,440 | 62.8% |
| grad-loop | 1 | 335.2 | 0.0%–0.0% | 2.006 | 0 / 3,608 | 0 / 1,440 | 62.4% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888544 | 0.888038 | -0.000506 |
| dockq_protein_protein_w | 1 | 0.945864 | 0.944976 | -0.000888 |
| gdt_ts | 4 | 0.914968 | 0.915398 | +0.000430 |
| lddt_inter_protein_ligand | 1 | 0.871378 | 0.861412 | -0.009966 |
| lddt_inter_protein_protein | 1 | 0.947863 | 0.949198 | +0.001335 |
| lddt_intra_complex | 3 | 0.945150 | 0.945064 | -0.000086 |
| lddt_intra_dna | 1 | 0.765588 | 0.765983 | +0.000395 |
| lddt_intra_protein | 1 | 0.983547 | 0.984329 | +0.000782 |
| lddt_intra_rna | 1 | 0.956954 | 0.955749 | -0.001204 |
| rasa | 1 | 0.536792 | 0.540242 | +0.003450 |
| rmsd | 4 | 1.013456 | 1.018506 | +0.005051 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | grad-loop | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.886441 | 0.889403 | +0.002962 |
| 1 | 0.885501 | 0.882906 | -0.002595 |
| 2 | 0.892995 | 0.892036 | -0.000959 |
| 3 | 0.885102 | 0.884521 | -0.000581 |
| 4 | 0.892680 | 0.891323 | -0.001358 |
| Mean | 0.888544 | 0.888038 | -0.000506 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.002968 | -0.000225 | +0.000064 | +0.000155 |
| 1 | +0.000182 | +0.000013 | +0.000049 | -0.002839 |
| 2 | +0.000201 | -0.000175 | +0.000009 | -0.000994 |
| 3 | -0.000160 | -0.000215 | -0.000006 | -0.000200 |
| 4 | -0.000544 | -0.000602 | -0.000017 | -0.000195 |
| Mean | +0.000529 | -0.000241 | +0.000020 | -0.000815 |
