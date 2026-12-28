## loss-reuse · cuEq dispatch · 1×8 H100 · 768 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5252 | 147.6 | 645.1 | 6139.6 | 69.12 | 492.3 | 96.9% | 5321.6 |
| cuEq | 1 | 12.8334 | 351.0 | 283.1 | 2593.1 | 59.74 | 474.4 | 92.2% | 2129.3 |
| loss-reuse | 1 | 12.6362 | 356.5 | 279.0 | 2553.5 | 59.36 | 479.0 | 92.8% | 2109.8 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0156× | 1.0155× | +0.1972 | +39.5 | -0.386 |
| Native | 1 | 2.4157× | 2.4044× | +17.8890 | +3586.1 | -9.762 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 12.860 | 15.288 | 1.213152 | 0.000000 | 0.000000 | 1.017339 |
| loss-reuse | 1 | 12.686 | 15.143 | 1.212650 | 0.002649 | 0.017949 | 1.017784 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 604.2 | 645.8 | 7,130 / 9,207 | 6.3% | 74.9% |
| loss-reuse | 1 | 604.1 | 646.5 | 7,274 / 9,064 | 5.0% | 74.9% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.884850 | 0.886061 | +0.001211 |
| dockq_protein_protein_w | 1 | 0.950583 | 0.950989 | +0.000406 |
| gdt_ts | 4 | 0.908280 | 0.908693 | +0.000412 |
| lddt_inter_protein_ligand | 1 | 0.833694 | 0.845677 | +0.011984 |
| lddt_inter_protein_protein | 1 | 0.944026 | 0.948793 | +0.004767 |
| lddt_intra_complex | 3 | 0.942506 | 0.941789 | -0.000717 |
| lddt_intra_dna | 1 | 0.772419 | 0.772255 | -0.000164 |
| lddt_intra_protein | 1 | 0.981982 | 0.979948 | -0.002034 |
| lddt_intra_rna | 1 | 0.952714 | 0.951999 | -0.000715 |
| rasa | 1 | 0.559778 | 0.553225 | -0.006553 |
| rmsd | 4 | 1.048428 | 1.053329 | +0.004901 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
