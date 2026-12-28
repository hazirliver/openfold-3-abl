## hybrid-attn · TPF both dispatch · 2×8 H100 · 640 tokens · 1 matched round

Training seed 43.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 20.2059 | 396.9 | 456.8 | 4093.8 | 47.23 | 485.1 | 94.9% | 3450.1 |
| cuEq | 1 | 9.6954 | 827.2 | 235.9 | 1981.1 | 46.74 | 443.1 | 88.4% | 1541.9 |
| TPF both | 1 | 9.3535 | 857.4 | 221.7 | 1905.3 | 47.23 | 447.1 | 88.0% | 1481.0 |
| hybrid-attn | 1 | 8.8970 | 901.4 | 214.7 | 1816.1 | 46.69 | 440.1 | 87.8% | 1405.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 1.0513× | 1.0491× | +0.4565 | +89.2 | -0.543 |
| cuEq | 1 | 1.0897× | 1.0908× | +0.7984 | +165.0 | -0.046 |
| Native | 1 | 2.2711× | 2.2542× | +11.3088 | +2277.7 | -0.543 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 9.409 | 10.928 | 1.196111 | 0.000000 | 0.000000 | 1.000628 |
| cuEq | 1 | 9.700 | 11.474 | 1.196033 | 0.001704 | 0.018045 | 0.933265 |
| hybrid-attn | 1 | 8.938 | 10.455 | 1.196446 | 0.001860 | 0.015744 | 0.963602 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against TPF both across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 597.1 | 637.8 | 9,286 / 13,408 | 7.6% | 66.1% |
| cuEq | 1 | 588.1 | 639.7 | 9,812 / 13,904 | 8.2% | 69.1% |
| hybrid-attn | 1 | 598.7 | 641.0 | 8,796 / 12,767 | 8.6% | 64.6% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

| Arm | Round | Enforced W | Mean / limit | P95 / limit | ≥90% power | 100% active and ≥90% power |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 700 | 63.9% | 85.3% | 0.1% | 0.1% |
| cuEq | 1 | 700 | 63.3% | 84.0% | 0.0% | 0.0% |
| hybrid-attn | 1 | 700 | 62.9% | 85.5% | 0.1% | 0.1% |

Each reading uses its own enforced power limit. Both final columns divide by all timed readings, including idle samples. The average of the readings can differ from time-weighted watts.

| Arm | Round | Counter W/GPU | Per-rank hit range | Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | Peak rank-update |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 447.4 | 0.0%–1.0% | 2.007 | 17 / 13,392 | 0 / 2,880 | 76.8% |
| cuEq | 1 | 443.5 | 0.0%–0.3% | 2.007 | 3 / 13,888 | 0 / 2,880 | 76.6% |
| hybrid-attn | 1 | 440.3 | 0.0%–1.3% | 2.007 | 16 / 12,751 | 0 / 2,880 | 77.0% |

A hit is a reading with 100% activity and ≥90% power. The range shows hit rates across ranks. Counter watts use the change in cumulative energy divided by elapsed time. Interval and rank-update counts use power alone, relative to the enforced limit. Rank updates interpolate counter readings at callback boundaries. Samples on different GPUs can coincide.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | TPF both | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889034 | 0.888649 | -0.000385 |
| dockq_protein_protein_w | 1 | 0.944737 | 0.946159 | +0.001422 |
| gdt_ts | 4 | 0.914195 | 0.914623 | +0.000429 |
| lddt_inter_protein_ligand | 1 | 0.864957 | 0.862128 | -0.002829 |
| lddt_inter_protein_protein | 1 | 0.948734 | 0.948458 | -0.000276 |
| lddt_intra_complex | 3 | 0.945130 | 0.944695 | -0.000435 |
| lddt_intra_dna | 1 | 0.768088 | 0.765933 | -0.002155 |
| lddt_intra_protein | 1 | 0.983617 | 0.982933 | -0.000684 |
| lddt_intra_rna | 1 | 0.958498 | 0.957541 | -0.000957 |
| rasa | 1 | 0.541784 | 0.545846 | +0.004062 |
| rmsd | 4 | 1.020883 | 1.013776 | -0.007108 |

Changes subtract TPF both from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | TPF both | cuEq | hybrid-attn | Change vs TPF both | Change vs cuEq |
|---|---:|---:|---:|---:|---:|
| 0 | 0.887773 | 0.885036 | 0.884124 | -0.003650 | -0.000913 |
| 1 | 0.880295 | 0.880733 | 0.880572 | +0.000277 | -0.000161 |
| 2 | 0.892816 | 0.896407 | 0.892501 | -0.000315 | -0.003906 |
| 3 | 0.887902 | 0.886901 | 0.887358 | -0.000545 | +0.000457 |
| 4 | 0.896385 | 0.897294 | 0.898692 | +0.002307 | +0.001398 |
| Mean | 0.889034 | 0.889274 | 0.888649 | -0.000385 | -0.000625 |

Contributions to selection change vs TPF both. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.003276 | -0.000207 | -0.000125 | -0.000041 |
| 1 | +0.000435 | -0.000205 | +0.000031 | +0.000016 |
| 2 | -0.000056 | -0.000343 | -0.000277 | +0.000361 |
| 3 | -0.000318 | -0.000180 | +0.000004 | -0.000051 |
| 4 | +0.002015 | -0.000022 | -0.000171 | +0.000486 |
| Mean | -0.000240 | -0.000191 | -0.000108 | +0.000154 |
