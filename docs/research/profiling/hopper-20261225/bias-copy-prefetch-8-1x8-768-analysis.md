## bias-copy · Hybrid attention dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5725 | 147.4 | 646.4 | 6149.4 | 69.12 | 498.3 | 96.7% | 5318.9 |
| Hybrid attention | 1 | 11.5993 | 388.4 | 250.4 | 2338.3 | 59.68 | 481.9 | 91.7% | 1913.8 |
| bias-copy | 1 | 11.4499 | 393.5 | 249.0 | 2309.9 | 59.68 | 481.8 | 91.3% | 1881.1 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 1.0130× | 1.0123× | +0.1493 | +28.3 | +0.000 |
| Native | 1 | 2.6701× | 2.6622× | +19.1226 | +3839.5 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 11.601 | 13.888 | 1.212764 | 0.000000 | 0.000000 | 0.980485 |
| bias-copy | 1 | 11.431 | 13.863 | 1.213167 | 0.002556 | 0.038215 | 1.027961 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid attention across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 622.0 | 671.1 | 6,292 / 8,320 | 6.4% | 73.4% |
| bias-copy | 1 | 624.1 | 663.0 | 6,144 / 8,215 | 6.2% | 72.9% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 700 | 68.8% | 88.9% | 1.8% | 1.7% |
| bias-copy | 1 | 700 | 68.8% | 89.2% | 2.2% | 2.1% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 481.1 | 0.0%–6.1% | 2.007 | 113 / 8,312 | 0 / 1,440 | 79.4% |
| bias-copy | 1 | 480.9 | 0.0%–6.2% | 2.007 | 156 / 8,207 | 0 / 1,440 | 81.2% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid attention | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889489 | 0.887973 | -0.001517 |
| dockq_protein_protein_w | 1 | 0.945065 | 0.917325 | -0.027740 |
| gdt_ts | 4 | 0.916065 | 0.915705 | -0.000361 |
| lddt_inter_protein_ligand | 1 | 0.867935 | 0.870941 | +0.003007 |
| lddt_inter_protein_protein | 1 | 0.951815 | 0.947054 | -0.004761 |
| lddt_intra_complex | 3 | 0.945347 | 0.944053 | -0.001293 |
| lddt_intra_dna | 1 | 0.767450 | 0.767913 | +0.000463 |
| lddt_intra_protein | 1 | 0.983718 | 0.980738 | -0.002979 |
| lddt_intra_rna | 1 | 0.957217 | 0.957333 | +0.000116 |
| rasa | 1 | 0.538388 | 0.538357 | -0.000032 |
| rmsd | 4 | 1.006236 | 1.006269 | +0.000034 |

Changes subtract Hybrid attention from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid attention | bias-copy | Change vs Hybrid attention |
|---|---:|---:|---:|
| 0 | 0.887587 | 0.886336 | -0.001251 |
| 1 | 0.885683 | 0.886799 | +0.001116 |
| 2 | 0.897000 | 0.893084 | -0.003916 |
| 3 | 0.885285 | 0.881847 | -0.003438 |
| 4 | 0.891893 | 0.891797 | -0.000095 |
| Mean | 0.889489 | 0.887973 | -0.001517 |

Contributions to selection change vs Hybrid attention. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.002558 | +0.000192 | +0.000054 | +0.001062 |
| 1 | +0.000816 | -0.000136 | -0.000000 | +0.000436 |
| 2 | -0.004260 | +0.000181 | -0.000011 | +0.000174 |
| 3 | -0.003748 | +0.000115 | +0.000100 | +0.000095 |
| 4 | +0.000075 | -0.000236 | -0.000026 | +0.000092 |
| Mean | -0.001935 | +0.000023 | +0.000023 | +0.000372 |
