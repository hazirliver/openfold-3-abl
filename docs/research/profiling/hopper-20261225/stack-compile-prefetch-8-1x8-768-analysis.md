## Hybrid + ordered BF16 + compiled loss · Hybrid + ordered BF16 dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5327 | 147.6 | 645.9 | 6141.8 | 69.12 | 495.3 | 96.9% | 5323.4 |
| Hybrid + ordered BF16 | 1 | 10.7633 | 418.6 | 233.7 | 2171.1 | 59.68 | 474.6 | 90.5% | 1752.6 |
| Hybrid + ordered BF16 + compiled loss | 1 | 10.1608 | 443.4 | 276.4 | 2105.3 | 49.08 | 487.1 | 89.4% | 1634.8 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + ordered BF16 | 1 | 1.0593× | 1.0312× | +0.6025 | +65.8 | -10.594 |
| Native | 1 | 3.0049× | 2.9172× | +20.3719 | +4036.4 | -20.036 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid + ordered BF16 | 1 | 10.889 | 12.723 | 1.213076 | 0.000000 | 0.000000 | 0.990761 |
| Hybrid + ordered BF16 + compiled loss | 1 | 10.098 | 11.959 | 1.213041 | 0.002780 | 0.051095 | 1.022239 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid + ordered BF16 across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + ordered BF16 | 1 | 632.4 | 659.4 | 5,656 / 7,719 | 6.6% | 70.0% |
| Hybrid + ordered BF16 + compiled loss | 1 | 633.4 | 663.0 | 5,395 / 7,287 | 2.8% | 73.8% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + ordered BF16 | 1 | 700 | 67.8% | 90.3% | 6.1% | 5.9% |
| Hybrid + ordered BF16 + compiled loss | 1 | 700 | 69.6% | 90.5% | 6.6% | 6.2% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid + ordered BF16 | 1 | 476.1 | 0.0%–19.1% | 2.007 | 232 / 7,711 | 0 / 1,440 | 80.4% |
| Hybrid + ordered BF16 + compiled loss | 1 | 487.9 | 0.0%–19.1% | 2.007 | 227 / 7,279 | 0 / 1,440 | 81.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid + ordered BF16 | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888454 | 0.888559 | +0.000105 |
| dockq_protein_protein_w | 1 | 0.917624 | 0.944969 | +0.027345 |
| gdt_ts | 4 | 0.913937 | 0.915316 | +0.001379 |
| lddt_inter_protein_ligand | 1 | 0.872670 | 0.869280 | -0.003391 |
| lddt_inter_protein_protein | 1 | 0.945368 | 0.946998 | +0.001631 |
| lddt_intra_complex | 3 | 0.944330 | 0.945108 | +0.000778 |
| lddt_intra_dna | 1 | 0.768481 | 0.765597 | -0.002884 |
| lddt_intra_protein | 1 | 0.981339 | 0.983562 | +0.002223 |
| lddt_intra_rna | 1 | 0.957016 | 0.957219 | +0.000204 |
| rasa | 1 | 0.542930 | 0.540280 | -0.002650 |
| rmsd | 4 | 1.021797 | 1.013264 | -0.008533 |

Changes subtract Hybrid + ordered BF16 from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid + ordered BF16 | Hybrid + ordered BF16 + compiled loss | Change vs Hybrid + ordered BF16 |
|---|---:|---:|---:|
| 0 | 0.885589 | 0.886140 | +0.000552 |
| 1 | 0.887238 | 0.885555 | -0.001683 |
| 2 | 0.892748 | 0.892286 | -0.000462 |
| 3 | 0.879290 | 0.885840 | +0.006549 |
| 4 | 0.897405 | 0.892973 | -0.004432 |
| Mean | 0.888454 | 0.888559 | +0.000105 |

Contributions to selection change vs Hybrid + ordered BF16. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000555 | +0.000007 | -0.000165 | +0.001265 |
| 1 | -0.001263 | +0.000024 | +0.000079 | -0.000524 |
| 2 | -0.000259 | +0.000023 | -0.000018 | -0.000209 |
| 3 | +0.006044 | +0.000213 | -0.000457 | +0.000750 |
| 4 | +0.000850 | -0.000063 | -0.000161 | -0.005058 |
| Mean | +0.000963 | +0.000041 | -0.000144 | -0.000755 |
