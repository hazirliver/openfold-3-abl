## graph-loop · cuEq dispatch · 2×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

All arms use the same bounded archive reader.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8605 | 801.0 | 158.1 | 1392.9 | 25.08 | 412.7 | 85.6% | 1056.8 |
| cuEq | 1 | 4.9494 | 1110.3 | 127.1 | 1018.0 | 25.10 | 337.5 | 75.5% | 672.8 |
| graph-loop | 1 | 4.7159 | 1165.3 | 119.2 | 968.0 | 25.21 | 344.0 | 82.7% | 701.6 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0495× | 1.0516× | +0.2335 | +50.0 | +0.105 |
| Native | 1 | 1.4548× | 1.4390× | +2.1446 | +425.0 | +0.123 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.809 | 6.231 | 1.223771 | 0.000000 | 0.000000 | 1.073034 |
| graph-loop | 1 | 4.284 | 8.530 | 1.223995 | 0.002621 | 0.031466 | 1.073029 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 518.7 | 554.6 | 3,020 / 7,099 | 13.5% | 26.6% |
| graph-loop | 1 | 519.6 | 553.9 | 3,479 / 6,759 | 22.3% | 21.6% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 48.2% | 74.1% | 0.0% | 0.0% |
| graph-loop | 1 | 700 | 49.1% | 74.2% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 335.0 | 0.0%–0.0% | 2.007 | 0 / 7,083 | 0 / 2,880 | 60.7% |
| graph-loop | 1 | 346.1 | 0.0%–0.0% | 2.007 | 0 / 6,743 | 0 / 2,880 | 66.5% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888728 | 0.889080 | +0.000351 |
| dockq_protein_protein_w | 1 | 0.945771 | 0.945273 | -0.000498 |
| gdt_ts | 4 | 0.915914 | 0.915145 | -0.000769 |
| lddt_inter_protein_ligand | 1 | 0.862243 | 0.867791 | +0.005548 |
| lddt_inter_protein_protein | 1 | 0.948879 | 0.948803 | -0.000076 |
| lddt_intra_complex | 3 | 0.945167 | 0.944908 | -0.000259 |
| lddt_intra_dna | 1 | 0.766151 | 0.766256 | +0.000105 |
| lddt_intra_protein | 1 | 0.982570 | 0.982586 | +0.000016 |
| lddt_intra_rna | 1 | 0.959412 | 0.959540 | +0.000128 |
| rasa | 1 | 0.543166 | 0.540302 | -0.002864 |
| rmsd | 4 | 1.009864 | 1.011008 | +0.001144 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | graph-loop | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.884460 | 0.884305 | -0.000155 |
| 1 | 0.881605 | 0.881383 | -0.000222 |
| 2 | 0.892587 | 0.893907 | +0.001320 |
| 3 | 0.887564 | 0.888184 | +0.000620 |
| 4 | 0.897425 | 0.897619 | +0.000194 |
| Mean | 0.888728 | 0.889080 | +0.000351 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000197 | -0.000026 | +0.000051 | +0.000017 |
| 1 | -0.000079 | -0.000157 | +0.000013 | +0.000001 |
| 2 | +0.000201 | +0.000125 | -0.000365 | +0.001359 |
| 3 | -0.000307 | +0.000474 | +0.000301 | +0.000152 |
| 4 | +0.000306 | -0.000287 | +0.000026 | +0.000149 |
| Mean | -0.000015 | +0.000026 | +0.000005 | +0.000336 |
