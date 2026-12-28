## msa-readinto · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8232 | 402.5 | 149.9 | 1378.1 | 24.18 | 411.5 | 81.8% | 1004.4 |
| cuEq | 1 | 5.1493 | 533.3 | 116.1 | 1043.0 | 24.20 | 334.1 | 74.4% | 690.0 |
| msa-readinto | 1 | 4.8625 | 564.7 | 116.6 | 991.8 | 24.20 | 350.2 | 74.8% | 654.6 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0590× | 1.0515× | +0.2868 | +51.1 | +0.000 |
| Native | 1 | 1.4032× | 1.3894× | +1.9607 | +386.2 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.779 | 7.505 | 1.244321 | 0.000000 | 0.000000 | 1.104134 |
| msa-readinto | 1 | 4.727 | 6.117 | 1.244332 | 0.002903 | 0.030018 | 1.124485 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 526.3 | 564.8 | 1,547 / 3,696 | 19.9% | 29.5% |
| msa-readinto | 1 | 530.9 | 563.9 | 1,459 / 3,487 | 11.0% | 35.8% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 47.7% | 75.2% | 0.0% | 0.0% |
| msa-readinto | 1 | 700 | 50.0% | 75.8% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 335.3 | 0.0%–0.0% | 2.006 | 0 / 3,688 | 0 / 1,440 | 62.9% |
| msa-readinto | 1 | 348.6 | 0.0%–0.0% | 2.007 | 0 / 3,479 | 0 / 1,440 | 62.2% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888872 | 0.888980 | +0.000108 |
| dockq_protein_protein_w | 1 | 0.944234 | 0.945832 | +0.001598 |
| gdt_ts | 4 | 0.912509 | 0.915039 | +0.002530 |
| lddt_inter_protein_ligand | 1 | 0.859332 | 0.871998 | +0.012666 |
| lddt_inter_protein_protein | 1 | 0.951032 | 0.948087 | -0.002946 |
| lddt_intra_complex | 3 | 0.945508 | 0.945051 | -0.000457 |
| lddt_intra_dna | 1 | 0.766692 | 0.766230 | -0.000463 |
| lddt_intra_protein | 1 | 0.984492 | 0.984135 | -0.000358 |
| lddt_intra_rna | 1 | 0.956193 | 0.956666 | +0.000473 |
| rasa | 1 | 0.544005 | 0.538238 | -0.005767 |
| rmsd | 4 | 1.029572 | 1.013220 | -0.016352 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | msa-readinto | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.888931 | 0.888074 | -0.000857 |
| 1 | 0.881987 | 0.885495 | +0.003509 |
| 2 | 0.896390 | 0.894407 | -0.001983 |
| 3 | 0.885120 | 0.885182 | +0.000062 |
| 4 | 0.891930 | 0.891739 | -0.000190 |
| Mean | 0.888872 | 0.888980 | +0.000108 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.000233 | +0.000076 | +0.000141 | -0.001308 |
| 1 | +0.000743 | +0.000276 | -0.000224 | +0.002714 |
| 2 | -0.004519 | -0.000127 | +0.000028 | +0.002634 |
| 3 | +0.000002 | +0.000042 | -0.000206 | +0.000224 |
| 4 | -0.000588 | +0.000206 | +0.000145 | +0.000047 |
| Mean | -0.000826 | +0.000095 | -0.000023 | +0.000862 |
