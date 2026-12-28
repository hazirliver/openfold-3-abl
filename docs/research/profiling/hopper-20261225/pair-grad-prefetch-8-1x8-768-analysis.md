## pair-grad · Hybrid attention dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5365 | 147.5 | 648.4 | 6144.9 | 69.12 | 501.2 | 96.9% | 5324.6 |
| Hybrid attention | 1 | 11.5472 | 390.2 | 249.4 | 2327.9 | 59.68 | 485.6 | 91.3% | 1897.7 |
| pair-grad | 1 | 10.7673 | 418.4 | 234.1 | 2172.2 | 59.68 | 481.9 | 90.6% | 1755.8 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 1.0724× | 1.0717× | +0.7799 | +155.7 | +0.000 |
| Native | 1 | 2.8360× | 2.8289× | +19.7692 | +3972.7 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 11.565 | 13.972 | 1.212937 | 0.000000 | 0.000000 | 1.061533 |
| pair-grad | 1 | 10.890 | 12.841 | 1.213293 | 0.002640 | 0.034412 | 1.000789 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against Hybrid attention across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 627.9 | 663.2 | 6,194 / 8,279 | 6.2% | 74.5% |
| pair-grad | 1 | 640.8 | 666.6 | 5,660 / 7,720 | 6.3% | 72.3% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 700 | 69.4% | 89.7% | 3.9% | 3.7% |
| pair-grad | 1 | 700 | 68.8% | 91.5% | 10.0% | 9.6% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid attention | 1 | 485.8 | 0.0%–17.2% | 2.007 | 219 / 8,271 | 0 / 1,440 | 81.8% |
| pair-grad | 1 | 482.3 | 0.3%–20.6% | 2.007 | 385 / 7,712 | 0 / 1,440 | 81.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | Hybrid attention | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.887559 | 0.888766 | +0.001207 |
| dockq_protein_protein_w | 1 | 0.915894 | 0.917201 | +0.001307 |
| gdt_ts | 4 | 0.917436 | 0.916424 | -0.001012 |
| lddt_inter_protein_ligand | 1 | 0.866623 | 0.866427 | -0.000197 |
| lddt_inter_protein_protein | 1 | 0.944888 | 0.948596 | +0.003709 |
| lddt_intra_complex | 3 | 0.944256 | 0.944776 | +0.000520 |
| lddt_intra_dna | 1 | 0.768370 | 0.766408 | -0.001962 |
| lddt_intra_protein | 1 | 0.981034 | 0.982402 | +0.001368 |
| lddt_intra_rna | 1 | 0.957702 | 0.957072 | -0.000630 |
| rasa | 1 | 0.542332 | 0.543829 | +0.001497 |
| rmsd | 4 | 0.995312 | 1.007421 | +0.012109 |

Changes subtract Hybrid attention from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | Hybrid attention | pair-grad | Change vs Hybrid attention |
|---|---:|---:|---:|
| 0 | 0.885226 | 0.885506 | +0.000280 |
| 1 | 0.886834 | 0.887075 | +0.000241 |
| 2 | 0.893323 | 0.893257 | -0.000065 |
| 3 | 0.880192 | 0.886361 | +0.006169 |
| 4 | 0.892218 | 0.891631 | -0.000587 |
| Mean | 0.887559 | 0.888766 | +0.001207 |

Contributions to selection change vs Hybrid attention. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.000041 | -0.000090 | +0.000008 | +0.000319 |
| 1 | -0.000267 | -0.000412 | +0.000016 | +0.000904 |
| 2 | +0.000110 | +0.000066 | +0.000008 | -0.000249 |
| 3 | +0.006534 | -0.000111 | -0.000694 | +0.000440 |
| 4 | -0.000072 | -0.000084 | +0.000170 | -0.000601 |
| Mean | +0.001269 | -0.000126 | -0.000098 | +0.000162 |
