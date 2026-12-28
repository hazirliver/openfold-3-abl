## pair-bf16 · Hybrid attention dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5373 | 147.5 | 646.1 | 6142.8 | 69.12 | 491.8 | 97.2% | 5342.0 |
| Hybrid attention | 1 | 11.5544 | 389.9 | 248.8 | 2328.6 | 59.68 | 476.5 | 91.9% | 1910.7 |
| pair-bf16 | 1 | 10.9564 | 411.2 | 237.9 | 2210.1 | 59.68 | 472.3 | 90.7% | 1789.6 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 1.0546× | 1.0536× | +0.5981 | +118.5 | +0.000 |
| Native | 1 | 2.7872× | 2.7795× | +19.5809 | +3932.8 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 11.623 | 13.898 | 1.212902 | 0.000000 | 0.000000 | 0.978137 |
| pair-bf16 | 1 | 11.102 | 12.980 | 1.213369 | 0.002927 | 0.058886 | 1.009265 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid attention across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 620.3 | 658.4 | 6,283 / 8,288 | 6.4% | 71.4% |
| pair-bf16 | 1 | 628.5 | 659.8 | 5,858 / 7,856 | 6.5% | 69.4% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 700 | 68.1% | 88.6% | 1.1% | 1.1% |
| pair-bf16 | 1 | 700 | 67.5% | 89.8% | 4.5% | 4.3% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 475.6 | 0.0%–5.8% | 2.007 | 80 / 8,280 | 0 / 1,440 | 79.9% |
| pair-bf16 | 1 | 473.1 | 0.0%–13.5% | 2.007 | 199 / 7,848 | 0 / 1,440 | 80.7% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid attention | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.887385 | 0.888018 | +0.000633 |
| dockq_protein_protein_w | 1 | 0.917228 | 0.916642 | -0.000586 |
| gdt_ts | 4 | 0.916128 | 0.914034 | -0.002095 |
| lddt_inter_protein_ligand | 1 | 0.864515 | 0.864183 | -0.000331 |
| lddt_inter_protein_protein | 1 | 0.945489 | 0.947988 | +0.002499 |
| lddt_intra_complex | 3 | 0.944242 | 0.944607 | +0.000366 |
| lddt_intra_dna | 1 | 0.767086 | 0.765761 | -0.001324 |
| lddt_intra_protein | 1 | 0.981054 | 0.982324 | +0.001269 |
| lddt_intra_rna | 1 | 0.957523 | 0.957578 | +0.000055 |
| rasa | 1 | 0.542604 | 0.540908 | -0.001697 |
| rmsd | 4 | 1.007345 | 1.017440 | +0.010095 |

Changes subtract Hybrid attention from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid attention | pair-bf16 | Change vs Hybrid attention |
|---|---:|---:|---:|
| 0 | 0.885307 | 0.886166 | +0.000859 |
| 1 | 0.884829 | 0.883005 | -0.001824 |
| 2 | 0.893309 | 0.892922 | -0.000386 |
| 3 | 0.880682 | 0.885915 | +0.005233 |
| 4 | 0.892798 | 0.892082 | -0.000716 |
| Mean | 0.887385 | 0.888018 | +0.000633 |

Contributions to selection change vs Hybrid attention. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000119 | -0.000104 | +0.000030 | +0.001053 |
| 1 | +0.000857 | -0.000035 | +0.000038 | -0.002684 |
| 2 | -0.000410 | +0.000088 | +0.000010 | -0.000073 |
| 3 | +0.005065 | -0.000036 | -0.000259 | +0.000464 |
| 4 | -0.000682 | +0.000142 | -0.000150 | -0.000027 |
| Mean | +0.000942 | +0.000011 | -0.000066 | -0.000254 |
