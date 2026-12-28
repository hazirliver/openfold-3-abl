## packed-qkv · TPF both dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.8658 | 349.1 | 158.4 | 1574.2 | 24.18 | 367.9 | 84.3% | 1194.1 |
| TPF both | 1 | 7.0228 | 391.0 | 134.1 | 1398.2 | 24.18 | 267.8 | 78.5% | 992.6 |
| packed-qkv | 1 | 7.0124 | 391.6 | 131.6 | 1393.8 | 24.18 | 265.1 | 79.6% | 1004.3 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 1.0015× | 1.0031× | +0.0104 | +4.3 | +0.000 |
| Native | 1 | 1.1217× | 1.1294× | +0.8534 | +180.4 | +0.000 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 5.752 | 13.431 | 1.244337 | 0.000000 | 0.000000 | 1.104667 |
| packed-qkv | 1 | 5.465 | 13.459 | 1.244703 | 0.003119 | 0.034265 | 1.100868 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against TPF both across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 512.9 | 548.4 | 2,786 / 5,040 | 56.3% | 14.3% |
| packed-qkv | 1 | 512.5 | 549.9 | 2,840 / 5,032 | 55.4% | 12.9% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | TPF both | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889433 | 0.890148 | +0.000715 |
| dockq_protein_protein_w | 1 | 0.950571 | 0.950750 | +0.000179 |
| gdt_ts | 4 | 0.911344 | 0.913454 | +0.002110 |
| lddt_inter_protein_ligand | 1 | 0.853218 | 0.869020 | +0.015802 |
| lddt_inter_protein_protein | 1 | 0.953347 | 0.951703 | -0.001644 |
| lddt_intra_complex | 3 | 0.943826 | 0.943436 | -0.000390 |
| lddt_intra_dna | 1 | 0.768735 | 0.769274 | +0.000539 |
| lddt_intra_protein | 1 | 0.986295 | 0.986166 | -0.000130 |
| lddt_intra_rna | 1 | 0.951841 | 0.950744 | -0.001097 |
| rasa | 1 | 0.552520 | 0.547525 | -0.004995 |
| rmsd | 4 | 1.038170 | 1.031531 | -0.006639 |

Changes subtract TPF both from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
