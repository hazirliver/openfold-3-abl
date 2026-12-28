## Grad + EMA · Compiled stack dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5780 | 147.3 | 647.3 | 6151.4 | 69.12 | 493.9 | 96.9% | 5331.1 |
| Compiled stack | 1 | 10.1837 | 442.4 | 278.5 | 2111.5 | 49.08 | 485.8 | 89.4% | 1639.2 |
| Grad + EMA | 1 | 9.9627 | 452.2 | 273.8 | 2067.1 | 49.08 | 495.4 | 91.0% | 1632.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Compiled stack | 1 | 1.0222× | 1.0215× | +0.2210 | +44.4 | +0.000 |
| Native | 1 | 3.0693× | 2.9759× | +20.6154 | +4084.3 | -20.036 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compiled stack | 1 | 10.205 | 11.995 | 1.213149 | 0.000000 | 0.000000 | 1.053366 |
| Grad + EMA | 1 | 10.079 | 11.694 | 1.213140 | 0.002772 | 0.043839 | 1.012181 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Compiled stack across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Compiled stack | 1 | 629.4 | 678.4 | 5,400 / 7,304 | 2.9% | 73.0% |
| Grad + EMA | 1 | 630.5 | 683.4 | 5,455 / 7,143 | 3.3% | 72.4% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Compiled stack | 1 | 700 | 69.4% | 89.9% | 4.7% | 4.5% |
| Grad + EMA | 1 | 700 | 70.8% | 90.1% | 5.3% | 5.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compiled stack | 1 | 486.9 | 0.0%–18.9% | 2.007 | 177 / 7,296 | 0 / 1,440 | 83.0% |
| Grad + EMA | 1 | 494.9 | 0.0%–23.0% | 2.007 | 186 / 7,135 | 0 / 1,440 | 85.7% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Compiled stack | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.890046 | 0.887949 | -0.002096 |
| dockq_protein_protein_w | 1 | 0.916955 | 0.946386 | +0.029431 |
| gdt_ts | 4 | 0.915882 | 0.913750 | -0.002131 |
| lddt_inter_protein_ligand | 1 | 0.868751 | 0.857450 | -0.011302 |
| lddt_inter_protein_protein | 1 | 0.954238 | 0.947745 | -0.006493 |
| lddt_intra_complex | 3 | 0.945355 | 0.944945 | -0.000409 |
| lddt_intra_dna | 1 | 0.768023 | 0.768995 | +0.000971 |
| lddt_intra_protein | 1 | 0.982731 | 0.983666 | +0.000935 |
| lddt_intra_rna | 1 | 0.956808 | 0.956751 | -0.000057 |
| rasa | 1 | 0.539574 | 0.544924 | +0.005350 |
| rmsd | 4 | 1.008139 | 1.022589 | +0.014450 |

Changes subtract Compiled stack from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Compiled stack | Grad + EMA | Change vs Compiled stack |
|---|---:|---:|---:|
| 0 | 0.887802 | 0.887785 | -0.000017 |
| 1 | 0.890719 | 0.883494 | -0.007225 |
| 2 | 0.892950 | 0.892398 | -0.000552 |
| 3 | 0.885563 | 0.886291 | +0.000728 |
| 4 | 0.893194 | 0.889778 | -0.003416 |
| Mean | 0.890046 | 0.887949 | -0.002096 |

Contributions to selection change vs Compiled stack. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000029 | +0.000083 | -0.000012 | -0.000059 |
| 1 | -0.003881 | +0.000080 | -0.000109 | -0.003315 |
| 2 | -0.000050 | -0.000153 | -0.000052 | -0.000297 |
| 3 | -0.000586 | +0.000091 | +0.000652 | +0.000572 |
| 4 | -0.002401 | -0.000158 | -0.000236 | -0.000621 |
| Mean | -0.001390 | -0.000011 | +0.000049 | -0.000744 |
