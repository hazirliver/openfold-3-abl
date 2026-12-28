## msa-readinto · cuEq dispatch · 2×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.9077 | 795.6 | 162.3 | 1405.6 | 25.08 | 414.0 | 84.8% | 1054.8 |
| cuEq | 1 | 5.1979 | 1057.3 | 135.7 | 1071.3 | 25.10 | 331.4 | 75.3% | 704.3 |
| msa-readinto | 1 | 4.9499 | 1110.2 | 127.7 | 1018.6 | 25.10 | 340.6 | 74.8% | 666.2 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0501× | 1.0517× | +0.2481 | +52.7 | +0.000 |
| Native | 1 | 1.3955× | 1.3799× | +1.9578 | +387.0 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.916 | 6.272 | 1.223432 | 0.000000 | 0.000000 | 1.193172 |
| msa-readinto | 1 | 4.786 | 6.185 | 1.223942 | 0.002272 | 0.016868 | 1.063433 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 522.7 | 556.2 | 3,268 / 7,456 | 19.6% | 28.1% |
| msa-readinto | 1 | 524.9 | 555.2 | 2,966 / 7,103 | 12.6% | 31.4% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 47.3% | 74.7% | 0.0% | 0.0% |
| msa-readinto | 1 | 700 | 48.6% | 75.0% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 330.5 | 0.0%–0.0% | 2.006 | 0 / 7,440 | 0 / 2,880 | 62.5% |
| msa-readinto | 1 | 340.6 | 0.0%–0.0% | 2.007 | 0 / 7,087 | 0 / 2,880 | 62.6% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888326 | 0.887097 | -0.001229 |
| dockq_protein_protein_w | 1 | 0.945543 | 0.945934 | +0.000392 |
| gdt_ts | 4 | 0.914862 | 0.915880 | +0.001018 |
| lddt_inter_protein_ligand | 1 | 0.864798 | 0.852195 | -0.012603 |
| lddt_inter_protein_protein | 1 | 0.948428 | 0.948547 | +0.000118 |
| lddt_intra_complex | 3 | 0.944832 | 0.945100 | +0.000268 |
| lddt_intra_dna | 1 | 0.765446 | 0.765886 | +0.000440 |
| lddt_intra_protein | 1 | 0.982513 | 0.982547 | +0.000034 |
| lddt_intra_rna | 1 | 0.958435 | 0.958736 | +0.000300 |
| rasa | 1 | 0.540251 | 0.542058 | +0.001807 |
| rmsd | 4 | 1.007464 | 1.009698 | +0.002233 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | msa-readinto | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.883860 | 0.882990 | -0.000870 |
| 1 | 0.881170 | 0.881087 | -0.000083 |
| 2 | 0.892443 | 0.892215 | -0.000228 |
| 3 | 0.886961 | 0.886604 | -0.000358 |
| 4 | 0.897195 | 0.892587 | -0.004609 |
| Mean | 0.888326 | 0.887097 | -0.001229 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.000340 | +0.000067 | +0.000010 | -0.001287 |
| 1 | -0.000237 | +0.000516 | -0.000264 | -0.000098 |
| 2 | -0.000048 | -0.000011 | -0.000010 | -0.000158 |
| 3 | +0.000032 | -0.000047 | +0.000000 | -0.000343 |
| 4 | +0.000102 | -0.000224 | +0.000374 | -0.004861 |
| Mean | +0.000038 | +0.000060 | +0.000022 | -0.001349 |
