## hybrid-attn · TPF both dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5485 | 147.5 | 645.5 | 6144.2 | 69.12 | 483.8 | 97.0% | 5335.0 |
| cuEq | 1 | 12.8238 | 351.3 | 283.1 | 2591.4 | 59.74 | 467.7 | 92.2% | 2128.4 |
| TPF both | 1 | 12.3767 | 364.0 | 270.5 | 2498.3 | 69.12 | 475.3 | 92.2% | 2052.9 |
| hybrid-attn | 1 | 11.5536 | 389.9 | 250.2 | 2329.9 | 59.68 | 467.0 | 90.8% | 1888.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 1.0712× | 1.0723× | +0.8231 | +168.4 | -9.442 |
| cuEq | 1 | 1.1099× | 1.1122× | +1.2702 | +261.5 | -0.066 |
| Native | 1 | 2.6441× | 2.6371× | +18.9949 | +3814.3 | -9.442 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 12.479 | 14.771 | 1.213226 | 0.000000 | 0.000000 | 1.029746 |
| cuEq | 1 | 12.892 | 15.492 | 1.212774 | 0.002655 | 0.031200 | 0.997479 |
| hybrid-attn | 1 | 11.589 | 13.909 | 1.213590 | 0.002801 | 0.028946 | 0.991029 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against TPF both across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 604.4 | 642.2 | 6,864 / 8,877 | 5.9% | 67.6% |
| cuEq | 1 | 590.4 | 631.8 | 7,128 / 9,197 | 6.3% | 72.9% |
| hybrid-attn | 1 | 603.2 | 646.8 | 6,203 / 8,287 | 6.0% | 70.0% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 700 | 67.9% | 86.3% | 0.2% | 0.2% |
| cuEq | 1 | 700 | 66.8% | 84.3% | 0.0% | 0.0% |
| hybrid-attn | 1 | 700 | 66.7% | 86.2% | 0.3% | 0.3% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 474.1 | 0.0%–1.4% | 2.007 | 29 / 8,869 | 0 / 1,440 | 77.3% |
| cuEq | 1 | 467.1 | 0.0%–0.1% | 2.007 | 4 / 9,189 | 0 / 1,440 | 75.8% |
| hybrid-attn | 1 | 468.6 | 0.0%–2.5% | 2.007 | 18 / 8,279 | 0 / 1,440 | 77.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | TPF both | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888127 | 0.888876 | +0.000749 |
| dockq_protein_protein_w | 1 | 0.946056 | 0.945142 | -0.000914 |
| gdt_ts | 4 | 0.916704 | 0.915706 | -0.000998 |
| lddt_inter_protein_ligand | 1 | 0.867738 | 0.866398 | -0.001340 |
| lddt_inter_protein_protein | 1 | 0.945637 | 0.947764 | +0.002127 |
| lddt_intra_complex | 3 | 0.944971 | 0.945292 | +0.000320 |
| lddt_intra_dna | 1 | 0.766662 | 0.767482 | +0.000820 |
| lddt_intra_protein | 1 | 0.982995 | 0.984057 | +0.001062 |
| lddt_intra_rna | 1 | 0.957683 | 0.957414 | -0.000269 |
| rasa | 1 | 0.541056 | 0.542110 | +0.001054 |
| rmsd | 4 | 0.998520 | 1.006599 | +0.008079 |

Changes subtract TPF both from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | TPF both | cuEq | hybrid-attn | Change vs TPF both | Change vs cuEq |
|---|---:|---:|---:|---:|---:|
| 0 | 0.885054 | 0.885169 | 0.888320 | +0.003267 | +0.003152 |
| 1 | 0.885432 | 0.885748 | 0.885545 | +0.000113 | -0.000203 |
| 2 | 0.892765 | 0.892341 | 0.892751 | -0.000015 | +0.000410 |
| 3 | 0.886189 | 0.883328 | 0.886207 | +0.000018 | +0.002879 |
| 4 | 0.891195 | 0.891758 | 0.891555 | +0.000360 | -0.000203 |
| Mean | 0.888127 | 0.887669 | 0.888876 | +0.000749 | +0.001207 |

Contributions to selection change vs TPF both. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.002265 | -0.000165 | +0.000127 | +0.001039 |
| 1 | +0.000190 | +0.000018 | -0.000131 | +0.000036 |
| 2 | -0.000022 | -0.000115 | -0.000006 | +0.000128 |
| 3 | +0.000099 | +0.000120 | +0.000047 | -0.000248 |
| 4 | +0.001455 | -0.000128 | +0.000168 | -0.001134 |
| Mean | +0.000797 | -0.000054 | +0.000041 | -0.000036 |
