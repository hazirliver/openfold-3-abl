## graph-loop · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

All arms use the same bounded archive reader.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7701 | 405.6 | 146.8 | 1365.4 | 24.18 | 414.5 | 82.1% | 1000.8 |
| cuEq | 1 | 4.7657 | 576.2 | 115.5 | 973.3 | 24.20 | 356.8 | 75.1% | 644.3 |
| graph-loop | 1 | 4.5531 | 603.1 | 104.5 | 924.0 | 24.30 | 365.0 | 80.7% | 661.2 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0467× | 1.0533× | +0.2125 | +49.3 | +0.105 |
| Native | 1 | 1.4869× | 1.4776× | +2.2169 | +441.3 | +0.123 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.688 | 5.860 | 1.244332 | 0.000000 | 0.000000 | 1.131501 |
| graph-loop | 1 | 4.169 | 8.509 | 1.244139 | 0.003427 | 0.029306 | 1.132060 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 530.0 | 555.8 | 1,373 / 3,416 | 9.2% | 37.3% |
| graph-loop | 1 | 532.9 | 555.6 | 1,578 / 3,268 | 19.4% | 33.7% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 700 | 51.0% | 75.7% | 0.0% | 0.0% |
| graph-loop | 1 | 700 | 52.1% | 76.1% | 0.0% | 0.0% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 353.0 | 0.0%–0.0% | 2.007 | 0 / 3,408 | 0 / 1,440 | 62.3% |
| graph-loop | 1 | 363.7 | 0.0%–0.0% | 2.007 | 0 / 3,260 | 0 / 1,440 | 66.2% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889311 | 0.889947 | +0.000636 |
| dockq_protein_protein_w | 1 | 0.944649 | 0.946952 | +0.002303 |
| gdt_ts | 4 | 0.913882 | 0.914002 | +0.000120 |
| lddt_inter_protein_ligand | 1 | 0.864323 | 0.868857 | +0.004534 |
| lddt_inter_protein_protein | 1 | 0.951900 | 0.953235 | +0.001335 |
| lddt_intra_complex | 3 | 0.944756 | 0.944444 | -0.000312 |
| lddt_intra_dna | 1 | 0.767180 | 0.766380 | -0.000800 |
| lddt_intra_protein | 1 | 0.982902 | 0.982150 | -0.000751 |
| lddt_intra_rna | 1 | 0.959038 | 0.956958 | -0.002080 |
| rasa | 1 | 0.539228 | 0.542261 | +0.003033 |
| rmsd | 4 | 1.027758 | 1.023114 | -0.004645 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | graph-loop | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.890975 | 0.887429 | -0.003546 |
| 1 | 0.883670 | 0.890751 | +0.007081 |
| 2 | 0.893310 | 0.892908 | -0.000402 |
| 3 | 0.886889 | 0.885940 | -0.000949 |
| 4 | 0.891711 | 0.892706 | +0.000995 |
| Mean | 0.889311 | 0.889947 | +0.000636 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.004421 | +0.000123 | +0.000112 | +0.000640 |
| 1 | +0.003897 | -0.000035 | -0.000054 | +0.003273 |
| 2 | -0.000244 | +0.000055 | +0.000019 | -0.000232 |
| 3 | +0.000633 | -0.002353 | -0.000054 | +0.000825 |
| 4 | +0.000865 | +0.000130 | -0.000224 | +0.000223 |
| Mean | +0.000146 | -0.000416 | -0.000040 | +0.000946 |
