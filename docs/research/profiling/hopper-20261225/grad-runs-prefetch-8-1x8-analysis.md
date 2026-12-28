## grad-runs · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7797 | 405.0 | 150.5 | 1370.8 | 24.18 | 412.5 | 82.8% | 1011.0 |
| cuEq | 1 | 5.1565 | 532.5 | 117.4 | 1045.5 | 24.20 | 333.9 | 73.7% | 684.4 |
| grad-runs | 1 | 5.0336 | 545.5 | 113.1 | 1019.1 | 24.20 | 338.4 | 75.9% | 687.3 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0244× | 1.0259× | +0.1229 | +26.4 | +0.000 |
| Native | 1 | 1.3469× | 1.3451× | +1.7461 | +351.7 | +0.018 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.768 | 8.707 | 1.244340 | 0.000000 | 0.000000 | 1.101908 |
| grad-runs | 1 | 4.638 | 8.425 | 1.244985 | 0.003674 | 0.056448 | 1.145138 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 523.2 | 553.6 | 1,508 / 3,696 | 18.1% | 30.5% |
| grad-runs | 1 | 523.6 | 554.4 | 1,611 / 3,608 | 20.1% | 28.5% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.885252 | 0.888174 | +0.002923 |
| dockq_protein_protein_w | 1 | 0.950617 | 0.950764 | +0.000146 |
| gdt_ts | 4 | 0.909336 | 0.912204 | +0.002868 |
| lddt_inter_protein_ligand | 1 | 0.836503 | 0.834846 | -0.001657 |
| lddt_inter_protein_protein | 1 | 0.946706 | 0.953413 | +0.006707 |
| lddt_intra_complex | 3 | 0.942330 | 0.943715 | +0.001386 |
| lddt_intra_dna | 1 | 0.768975 | 0.769461 | +0.000486 |
| lddt_intra_protein | 1 | 0.982228 | 0.986658 | +0.004430 |
| lddt_intra_rna | 1 | 0.950635 | 0.951445 | +0.000810 |
| rasa | 1 | 0.559036 | 0.560310 | +0.001274 |
| rmsd | 4 | 1.040446 | 1.032903 | -0.007543 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
