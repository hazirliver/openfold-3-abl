## loss-compile · cuEq dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5794 | 147.3 | 647.6 | 6151.9 | 69.12 | 498.6 | 96.9% | 5332.0 |
| cuEq | 1 | 12.8832 | 349.7 | 284.6 | 2603.6 | 59.74 | 478.4 | 92.1% | 2135.0 |
| loss-compile | 1 | 12.2510 | 367.7 | 327.9 | 2533.1 | 49.15 | 490.4 | 92.0% | 2028.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0516× | 1.0278× | +0.6322 | +70.5 | -10.594 |
| Native | 1 | 2.4961× | 2.4286× | +18.3285 | +3618.8 | -19.971 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 12.958 | 15.551 | 1.212665 | 0.000000 | 0.000000 | 1.008186 |
| loss-compile | 1 | 12.136 | 14.604 | 1.212866 | 0.002677 | 0.034022 | 0.979067 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 603.2 | 653.2 | 7,123 / 9,240 | 5.7% | 77.7% |
| loss-compile | 1 | 603.7 | 651.9 | 6,936 / 8,784 | 3.0% | 80.2% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 68.3% | 86.2% | 0.4% | 0.4% |
| loss-compile | 1 | 700 | 70.1% | 86.2% | 0.4% | 0.4% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 478.6 | 0.0%–2.0% | 2.007 | 41 / 9,232 | 0 / 1,440 | 78.2% |
| loss-compile | 1 | 489.0 | 0.0%–2.1% | 2.007 | 29 / 8,776 | 0 / 1,440 | 79.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889156 | 0.889382 | +0.000226 |
| dockq_protein_protein_w | 1 | 0.915884 | 0.917563 | +0.001679 |
| gdt_ts | 4 | 0.913691 | 0.916806 | +0.003115 |
| lddt_inter_protein_ligand | 1 | 0.864654 | 0.863876 | -0.000778 |
| lddt_inter_protein_protein | 1 | 0.952463 | 0.952463 | -0.000000 |
| lddt_intra_complex | 3 | 0.944364 | 0.944805 | +0.000441 |
| lddt_intra_dna | 1 | 0.767927 | 0.767406 | -0.000521 |
| lddt_intra_protein | 1 | 0.981764 | 0.982075 | +0.000311 |
| lddt_intra_rna | 1 | 0.957284 | 0.957460 | +0.000175 |
| rasa | 1 | 0.541318 | 0.543210 | +0.001892 |
| rmsd | 4 | 1.019220 | 1.004963 | -0.014257 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | loss-compile | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.885916 | 0.885512 | -0.000404 |
| 1 | 0.889087 | 0.890298 | +0.001211 |
| 2 | 0.892564 | 0.891769 | -0.000795 |
| 3 | 0.886043 | 0.887186 | +0.001143 |
| 4 | 0.892172 | 0.892147 | -0.000025 |
| Mean | 0.889156 | 0.889382 | +0.000226 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000010 | +0.000326 | -0.000134 | -0.000587 |
| 1 | +0.000305 | -0.000158 | -0.000005 | +0.001069 |
| 2 | -0.000273 | +0.000172 | +0.000016 | -0.000710 |
| 3 | +0.000121 | +0.000157 | -0.000022 | +0.000887 |
| 4 | +0.000246 | -0.000321 | +0.000014 | +0.000037 |
| Mean | +0.000078 | +0.000035 | -0.000026 | +0.000139 |
