## bias-sdpa · Hybrid attention dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5588 | 147.4 | 647.5 | 6148.0 | 69.12 | 491.3 | 97.0% | 5335.5 |
| Hybrid attention | 1 | 11.5490 | 390.1 | 249.5 | 2328.3 | 59.68 | 476.2 | 91.3% | 1897.1 |
| bias-sdpa | 1 | 11.1806 | 402.9 | 242.7 | 2255.1 | 59.68 | 475.7 | 91.0% | 1830.9 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 1.0329× | 1.0324× | +0.3684 | +73.1 | +0.000 |
| Native | 1 | 2.7332× | 2.7262× | +19.3782 | +3892.9 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 11.598 | 13.965 | 1.213062 | 0.000000 | 0.000000 | 1.042936 |
| bias-sdpa | 1 | 11.225 | 13.506 | 1.212908 | 0.002920 | 0.040711 | 1.005080 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid attention across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 619.9 | 655.5 | 6,298 / 8,279 | 6.2% | 72.0% |
| bias-sdpa | 1 | 620.8 | 665.1 | 5,985 / 8,023 | 6.4% | 72.9% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 700 | 68.0% | 88.6% | 1.0% | 0.9% |
| bias-sdpa | 1 | 700 | 67.9% | 88.7% | 1.2% | 1.1% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 475.6 | 0.0%–3.9% | 2.007 | 72 / 8,271 | 0 / 1,440 | 80.7% |
| bias-sdpa | 1 | 475.8 | 0.0%–6.3% | 2.007 | 90 / 8,015 | 0 / 1,440 | 80.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid attention | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889627 | 0.890055 | +0.000427 |
| dockq_protein_protein_w | 1 | 0.915762 | 0.916529 | +0.000766 |
| gdt_ts | 4 | 0.915236 | 0.916326 | +0.001090 |
| lddt_inter_protein_ligand | 1 | 0.865293 | 0.869784 | +0.004491 |
| lddt_inter_protein_protein | 1 | 0.953679 | 0.955497 | +0.001818 |
| lddt_intra_complex | 3 | 0.944591 | 0.944562 | -0.000029 |
| lddt_intra_dna | 1 | 0.766651 | 0.768011 | +0.001360 |
| lddt_intra_protein | 1 | 0.982013 | 0.981137 | -0.000876 |
| lddt_intra_rna | 1 | 0.957347 | 0.957334 | -0.000013 |
| rasa | 1 | 0.541926 | 0.538447 | -0.003479 |
| rmsd | 4 | 1.012975 | 1.004524 | -0.008450 |

Changes subtract Hybrid attention from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid attention | bias-sdpa | Change vs Hybrid attention |
|---|---:|---:|---:|
| 0 | 0.884764 | 0.886359 | +0.001595 |
| 1 | 0.892789 | 0.892864 | +0.000075 |
| 2 | 0.892887 | 0.892952 | +0.000065 |
| 3 | 0.885881 | 0.885991 | +0.000110 |
| 4 | 0.891815 | 0.892108 | +0.000293 |
| Mean | 0.889627 | 0.890055 | +0.000427 |

Contributions to selection change vs Hybrid attention. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.000375 | -0.000025 | +0.000079 | +0.001166 |
| 1 | +0.000876 | -0.000013 | -0.000321 | -0.000467 |
| 2 | -0.000095 | +0.000113 | -0.000003 | +0.000050 |
| 3 | +0.000111 | +0.000125 | +0.000419 | -0.000544 |
| 4 | -0.000089 | -0.000213 | +0.000167 | +0.000429 |
| Mean | +0.000236 | -0.000003 | +0.000068 | +0.000127 |
