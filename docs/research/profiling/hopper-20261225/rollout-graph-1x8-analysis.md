## rollout-graph · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.9814 | 344.1 | 158.9 | 1595.6 | 24.18 | 374.5 | 84.8% | 1218.0 |
| cuEq | 1 | 7.2049 | 381.1 | 147.3 | 1444.0 | 24.20 | 274.2 | 77.3% | 1002.4 |
| rollout-graph | 1 | 7.0661 | 388.6 | 144.8 | 1416.6 | 24.30 | 278.2 | 81.2% | 1033.2 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0196× | 1.0194× | +0.1388 | +27.4 | +0.105 |
| Native | 1 | 1.1295× | 1.1263× | +0.9154 | +178.9 | +0.123 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 5.772 | 13.689 | 1.243613 | 0.000000 | 0.000000 | 1.121354 |
| rollout-graph | 1 | 5.544 | 13.952 | 1.244560 | 0.003778 | 0.045980 | 1.110369 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 518.2 | 548.9 | 2,793 / 5,167 | 55.0% | 18.0% |
| rollout-graph | 1 | 516.1 | 541.7 | 2,964 / 5,064 | 56.5% | 15.3% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888797 | 0.887177 | -0.001620 |
| dockq_protein_protein_w | 1 | 0.950636 | 0.950790 | +0.000154 |
| gdt_ts | 4 | 0.911449 | 0.911100 | -0.000349 |
| lddt_inter_protein_ligand | 1 | 0.867171 | 0.848007 | -0.019164 |
| lddt_inter_protein_protein | 1 | 0.947117 | 0.946229 | -0.000888 |
| lddt_intra_complex | 3 | 0.942508 | 0.942363 | -0.000145 |
| lddt_intra_dna | 1 | 0.769500 | 0.768966 | -0.000534 |
| lddt_intra_protein | 1 | 0.982176 | 0.982578 | +0.000402 |
| lddt_intra_rna | 1 | 0.951096 | 0.951666 | +0.000570 |
| rasa | 1 | 0.555062 | 0.561542 | +0.006480 |
| rmsd | 4 | 1.037047 | 1.035611 | -0.001436 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
