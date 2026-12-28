## prefetch-8 · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

Only the candidate uses ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.9796 | 344.1 | 160.2 | 1596.5 | 24.18 | 378.4 | 85.4% | 1227.3 |
| cuEq | 1 | 7.1751 | 382.7 | 148.4 | 1439.8 | 24.20 | 275.8 | 78.0% | 1007.2 |
| prefetch-8 | 1 | 5.1723 | 530.9 | 117.0 | 1048.0 | 24.20 | 333.9 | 74.3% | 691.9 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.3872× | 1.3738× | +2.0028 | +391.7 | +0.000 |
| Native | 1 | 1.5428× | 1.5233× | +2.8073 | +548.4 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 5.761 | 13.384 | 1.244374 | 0.000000 | 0.000000 | 1.132509 |
| prefetch-8 | 1 | 4.790 | 8.229 | 1.244032 | 0.003563 | 0.042424 | 1.087854 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 519.1 | 560.8 | 2,831 / 5,147 | 53.2% | 15.8% |
| prefetch-8 | 1 | 528.6 | 562.0 | 1,561 / 3,711 | 18.7% | 29.7% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889144 | 0.890927 | +0.001783 |
| dockq_protein_protein_w | 1 | 0.950704 | 0.950624 | -0.000080 |
| gdt_ts | 4 | 0.907375 | 0.913154 | +0.005778 |
| lddt_inter_protein_ligand | 1 | 0.847646 | 0.867771 | +0.020125 |
| lddt_inter_protein_protein | 1 | 0.952755 | 0.953988 | +0.001233 |
| lddt_intra_complex | 3 | 0.943774 | 0.943512 | -0.000261 |
| lddt_intra_dna | 1 | 0.771904 | 0.769000 | -0.002904 |
| lddt_intra_protein | 1 | 0.986529 | 0.986244 | -0.000285 |
| lddt_intra_rna | 1 | 0.951966 | 0.951439 | -0.000527 |
| rasa | 1 | 0.555028 | 0.549280 | -0.005749 |
| rmsd | 4 | 1.056087 | 1.031628 | -0.024458 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
