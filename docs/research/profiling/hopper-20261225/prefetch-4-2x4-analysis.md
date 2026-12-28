## prefetch-4 · cuEq dispatch · 2×4 H100 · 384 tokens · 1 matched round

Training seed 42.

Only the candidate uses ordered prefetch depth 4.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.6105 | 360.8 | 154.7 | 1524.6 | 24.18 | 380.0 | 85.7% | 1173.9 |
| cuEq | 1 | 6.8947 | 398.3 | 143.5 | 1384.0 | 24.20 | 276.7 | 79.5% | 986.1 |
| prefetch-4 | 1 | 5.5579 | 494.1 | 118.0 | 1118.4 | 24.20 | 312.2 | 76.9% | 769.5 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.2405× | 1.2375× | +1.3369 | +265.6 | +0.000 |
| Native | 1 | 1.3693× | 1.3632× | +2.0527 | +406.2 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 5.556 | 13.123 | 1.244970 | 0.000000 | 0.000000 | 1.192292 |
| prefetch-4 | 1 | 4.742 | 11.125 | 1.244407 | 0.003880 | 0.039439 | 1.157029 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 513.3 | 549.1 | 2,762 / 4,943 | 51.4% | 14.6% |
| prefetch-4 | 1 | 517.4 | 552.2 | 1,887 / 3,987 | 32.7% | 20.8% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889290 | 0.886521 | -0.002768 |
| dockq_protein_protein_w | 1 | 0.950649 | 0.950866 | +0.000217 |
| gdt_ts | 4 | 0.911292 | 0.914370 | +0.003078 |
| lddt_inter_protein_ligand | 1 | 0.847983 | 0.860999 | +0.013016 |
| lddt_inter_protein_protein | 1 | 0.953002 | 0.948152 | -0.004849 |
| lddt_intra_complex | 3 | 0.943592 | 0.941724 | -0.001868 |
| lddt_intra_dna | 1 | 0.768807 | 0.769009 | +0.000202 |
| lddt_intra_protein | 1 | 0.986658 | 0.980440 | -0.006218 |
| lddt_intra_rna | 1 | 0.951459 | 0.951771 | +0.000313 |
| rasa | 1 | 0.557157 | 0.543546 | -0.013612 |
| rmsd | 4 | 1.035213 | 1.029135 | -0.006078 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
