## rollout-graph · cuEq dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8327 | 401.9 | 150.6 | 1380.5 | 24.18 | 414.7 | 84.8% | 1043.5 |
| cuEq | 1 | 5.0748 | 541.1 | 116.4 | 1029.8 | 24.20 | 337.0 | 74.1% | 677.0 |
| rollout-graph | 1 | 5.0198 | 547.0 | 111.1 | 1014.7 | 24.30 | 341.5 | 77.8% | 702.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 1.0110× | 1.0149× | +0.0550 | +15.1 | +0.105 |
| Native | 1 | 1.3611× | 1.3606× | +1.8129 | +365.9 | +0.123 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 4.787 | 7.428 | 1.244964 | 0.000000 | 0.000000 | 1.277935 |
| rollout-graph | 1 | 4.556 | 9.119 | 1.243850 | 0.004144 | 0.058492 | 1.085097 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against cuEq across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| cuEq | 1 | 522.4 | 546.6 | 1,505 / 3,643 | 16.5% | 31.2% |
| rollout-graph | 1 | 523.1 | 545.6 | 1,646 / 3,600 | 24.2% | 29.5% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | cuEq | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.888407 | 0.887571 | -0.000836 |
| dockq_protein_protein_w | 1 | 0.917288 | 0.945512 | +0.028223 |
| gdt_ts | 4 | 0.913610 | 0.911591 | -0.002018 |
| lddt_inter_protein_ligand | 1 | 0.870010 | 0.857070 | -0.012939 |
| lddt_inter_protein_protein | 1 | 0.946469 | 0.948021 | +0.001552 |
| lddt_intra_complex | 3 | 0.944059 | 0.944470 | +0.000410 |
| lddt_intra_dna | 1 | 0.764526 | 0.767129 | +0.002603 |
| lddt_intra_protein | 1 | 0.981174 | 0.982697 | +0.001523 |
| lddt_intra_rna | 1 | 0.958926 | 0.956317 | -0.002610 |
| rasa | 1 | 0.541868 | 0.545102 | +0.003234 |
| rmsd | 4 | 1.021384 | 1.038559 | +0.017175 |

Changes subtract cuEq from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | cuEq | rollout-graph | Change vs cuEq |
|---|---:|---:|---:|
| 0 | 0.886865 | 0.886149 | -0.000716 |
| 1 | 0.887493 | 0.882187 | -0.005306 |
| 2 | 0.893488 | 0.892526 | -0.000962 |
| 3 | 0.881457 | 0.885095 | +0.003638 |
| 4 | 0.892731 | 0.891897 | -0.000835 |
| Mean | 0.888407 | 0.887571 | -0.000836 |

Contributions to selection change vs cuEq. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | -0.000495 | +0.000147 | +0.000138 | -0.000506 |
| 1 | -0.001474 | -0.000290 | +0.000069 | -0.003612 |
| 2 | -0.000216 | +0.000040 | +0.000022 | -0.000809 |
| 3 | +0.006384 | -0.002208 | +0.000235 | -0.000773 |
| 4 | -0.000356 | -0.000299 | +0.000187 | -0.000366 |
| Mean | +0.000769 | -0.000522 | +0.000130 | -0.001213 |
