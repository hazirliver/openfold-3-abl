## pair-norm · Hybrid attention dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5774 | 147.3 | 646.8 | 6150.7 | 69.12 | 504.2 | 96.7% | 5321.9 |
| Hybrid attention | 1 | 11.5708 | 389.4 | 250.2 | 2332.9 | 59.68 | 488.2 | 91.2% | 1898.4 |
| pair-norm | 1 | 11.2094 | 401.9 | 243.8 | 2261.4 | 59.68 | 487.7 | 90.6% | 1828.6 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 1.0322× | 1.0316× | +0.3614 | +71.5 | +0.000 |
| Native | 1 | 2.7278× | 2.7198× | +19.3680 | +3889.3 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 11.546 | 13.925 | 1.213132 | 0.000000 | 0.000000 | 1.030677 |
| pair-norm | 1 | 11.330 | 13.284 | 1.213172 | 0.002487 | 0.043300 | 1.048000 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid attention across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 636.1 | 694.3 | 6,212 / 8,297 | 6.2% | 75.1% |
| pair-norm | 1 | 641.9 | 687.2 | 5,949 / 8,039 | 6.6% | 74.8% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 700 | 69.7% | 90.9% | 7.6% | 7.4% |
| pair-norm | 1 | 700 | 69.7% | 91.7% | 9.3% | 9.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 488.7 | 0.0%–28.8% | 2.007 | 414 / 8,289 | 0 / 1,440 | 83.1% |
| pair-norm | 1 | 487.1 | 0.0%–27.5% | 2.007 | 461 / 8,031 | 0 / 1,440 | 84.4% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid attention | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.887625 | 0.888977 | +0.001352 |
| dockq_protein_protein_w | 1 | 0.946205 | 0.946678 | +0.000473 |
| gdt_ts | 4 | 0.916401 | 0.914838 | -0.001563 |
| lddt_inter_protein_ligand | 1 | 0.869356 | 0.860576 | -0.008780 |
| lddt_inter_protein_protein | 1 | 0.945805 | 0.954373 | +0.008568 |
| lddt_intra_complex | 3 | 0.944086 | 0.944636 | +0.000550 |
| lddt_intra_dna | 1 | 0.767148 | 0.770358 | +0.003209 |
| lddt_intra_protein | 1 | 0.981241 | 0.981404 | +0.000163 |
| lddt_intra_rna | 1 | 0.956923 | 0.957190 | +0.000267 |
| rasa | 1 | 0.539614 | 0.540035 | +0.000421 |
| rmsd | 4 | 1.003752 | 1.015145 | +0.011393 |

Changes subtract Hybrid attention from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid attention | pair-norm | Change vs Hybrid attention |
|---|---:|---:|---:|
| 0 | 0.885420 | 0.886033 | +0.000614 |
| 1 | 0.885545 | 0.890601 | +0.005057 |
| 2 | 0.893329 | 0.892668 | -0.000661 |
| 3 | 0.881151 | 0.886666 | +0.005515 |
| 4 | 0.892679 | 0.888914 | -0.003765 |
| Mean | 0.887625 | 0.888977 | +0.001352 |

Contributions to selection change vs Hybrid attention. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000044 | +0.000134 | +0.000022 | +0.000502 |
| 1 | +0.007428 | +0.000150 | +0.000006 | -0.002527 |
| 2 | -0.000428 | -0.000004 | +0.000167 | -0.000396 |
| 3 | +0.005006 | +0.000163 | +0.000404 | -0.000059 |
| 4 | -0.001047 | -0.000177 | +0.000204 | -0.002745 |
| Mean | +0.002183 | +0.000053 | +0.000160 | -0.001045 |
