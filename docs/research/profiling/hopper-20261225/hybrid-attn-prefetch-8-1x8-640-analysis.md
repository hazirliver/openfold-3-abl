## hybrid-attn · TPF both dispatch · 1×8 H100 · 640 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 19.5486 | 204.6 | 415.7 | 3934.4 | 47.23 | 490.4 | 94.8% | 3335.7 |
| cuEq | 1 | 9.2674 | 431.5 | 210.5 | 1878.6 | 43.15 | 455.3 | 89.1% | 1485.7 |
| TPF both | 1 | 8.9770 | 445.5 | 197.1 | 1812.9 | 47.23 | 460.4 | 89.4% | 1443.9 |
| hybrid-attn | 1 | 8.5046 | 470.3 | 189.6 | 1720.4 | 43.10 | 450.9 | 87.3% | 1336.7 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 1.0556× | 1.0538× | +0.4724 | +92.5 | -4.129 |
| cuEq | 1 | 1.0897× | 1.0919× | +0.7628 | +158.1 | -0.046 |
| Native | 1 | 2.2986× | 2.2869× | +11.0440 | +2214.0 | -4.129 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 8.989 | 10.607 | 1.224602 | 0.000000 | 0.000000 | 1.077403 |
| cuEq | 1 | 9.184 | 11.069 | 1.224558 | 0.002866 | 0.027096 | 1.016419 |
| hybrid-attn | 1 | 8.562 | 10.086 | 1.224137 | 0.003114 | 0.043287 | 1.021807 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against TPF both across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 599.3 | 637.4 | 4,538 / 6,432 | 5.5% | 65.7% |
| cuEq | 1 | 588.5 | 626.2 | 4,681 / 6,648 | 5.4% | 70.1% |
| hybrid-attn | 1 | 600.6 | 632.5 | 4,092 / 6,097 | 6.3% | 68.0% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 5 evaluation seeds

| Metric | Eligible targets | TPF both | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.887763 | 0.887480 | -0.000283 |
| dockq_protein_protein_w | 1 | 0.915500 | 0.947926 | +0.032426 |
| gdt_ts | 4 | 0.914338 | 0.913238 | -0.001099 |
| lddt_inter_protein_ligand | 1 | 0.860596 | 0.864717 | +0.004121 |
| lddt_inter_protein_protein | 1 | 0.948455 | 0.948330 | -0.000125 |
| lddt_intra_complex | 3 | 0.944585 | 0.944100 | -0.000485 |
| lddt_intra_dna | 1 | 0.765859 | 0.764063 | -0.001797 |
| lddt_intra_protein | 1 | 0.982339 | 0.981210 | -0.001130 |
| lddt_intra_rna | 1 | 0.956730 | 0.956987 | +0.000257 |
| rasa | 1 | 0.542811 | 0.539241 | -0.003570 |
| rmsd | 4 | 1.021163 | 1.024888 | +0.003724 |

Changes subtract TPF both from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.

Weighted selection by evaluation seed. Each arm reuses its first training checkpoint across the same four targets.

| Seed | TPF both | cuEq | hybrid-attn | Change vs TPF both | Change vs cuEq |
|---|---:|---:|---:|---:|---:|
| 0 | 0.886037 | 0.884611 | 0.886009 | -0.000028 | +0.001398 |
| 1 | 0.882387 | 0.886616 | 0.882769 | +0.000381 | -0.003847 |
| 2 | 0.892786 | 0.893060 | 0.893787 | +0.001002 | +0.000727 |
| 3 | 0.885058 | 0.879634 | 0.881951 | -0.003107 | +0.002317 |
| 4 | 0.892548 | 0.893631 | 0.892885 | +0.000337 | -0.000746 |
| Mean | 0.887763 | 0.887510 | 0.887480 | -0.000283 | -0.000030 |

Contributions to selection change vs TPF both. Each metric splits its weight among eligible targets. Rows sum to the paired change before rounding.

| Seed | 7fb8 | 7kud | 7ohe | 7vus |
|---|---:|---:|---:|---:|
| 0 | +0.000414 | +0.000021 | +0.000025 | -0.000489 |
| 1 | +0.000351 | +0.000069 | -0.000301 | +0.000261 |
| 2 | +0.000447 | +0.000034 | -0.000007 | +0.000529 |
| 3 | -0.003276 | -0.000018 | -0.000007 | +0.000194 |
| 4 | +0.000496 | +0.000152 | -0.000160 | -0.000151 |
| Mean | -0.000314 | +0.000051 | -0.000090 | +0.000069 |
