## prefetch-8 · cuEq dispatch · 2×8 H100 · 384 tokens · 1 matched round

Training seed 42.

Only the candidate uses ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.2727 | 664.3 | 174.2 | 1663.3 | 25.08 | 357.5 | 86.0% | 1281.2 |
| cuEq | 1 | 7.5745 | 725.5 | 158.0 | 1521.3 | 25.10 | 260.2 | 81.1% | 1105.6 |
| prefetch-8 | 1 | 5.1877 | 1059.3 | 135.6 | 1069.3 | 25.10 | 326.5 | 76.2% | 711.3 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.4601× | 1.4227× | +2.3867 | +452.0 | +0.000 |
| Native | 1 | 1.5947× | 1.5555× | +3.0850 | +594.0 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 6.413 | 14.420 | 1.223654 | 0.000000 | 0.000000 | 1.174997 |
| prefetch-8 | 1 | 4.869 | 6.983 | 1.223727 | 0.002003 | 0.017833 | 1.052706 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 505.1 | 545.2 | 6,392 / 10,875 | 58.1% | 10.7% |
| prefetch-8 | 1 | 513.9 | 558.4 | 3,329 / 7,440 | 20.6% | 23.4% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.884193 | 0.889076 | +0.004883 |
| dockq_protein_protein_w | 1 | 0.948596 | 0.950663 | +0.002067 |
| gdt_ts | 4 | 0.910715 | 0.910522 | -0.000194 |
| lddt_inter_protein_ligand | 1 | 0.841018 | 0.840010 | -0.001009 |
| lddt_inter_protein_protein | 1 | 0.943977 | 0.961698 | +0.017721 |
| lddt_intra_complex | 3 | 0.942324 | 0.943383 | +0.001060 |
| lddt_intra_dna | 1 | 0.768043 | 0.769678 | +0.001635 |
| lddt_intra_protein | 1 | 0.981710 | 0.982319 | +0.000609 |
| lddt_intra_rna | 1 | 0.952546 | 0.953455 | +0.000909 |
| rasa | 1 | 0.549862 | 0.551167 | +0.001306 |
| rmsd | 4 | 1.040957 | 1.040367 | -0.000590 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
