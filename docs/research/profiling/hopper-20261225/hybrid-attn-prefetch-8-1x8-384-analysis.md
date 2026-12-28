## hybrid-attn · TPF both dispatch · 1×8 H100 · 384 tokens · 1 matched round

Training seed 42.

All arms use ordered prefetch depth 8.

| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | Peak GiB | Mean W/GPU | GPU active | Active s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8620 | 400.2 | 151.3 | 1386.5 | 24.18 | 415.7 | 81.7% | 1009.5 |
| cuEq | 1 | 5.2096 | 527.1 | 117.1 | 1054.7 | 24.20 | 333.8 | 74.2% | 696.2 |
| TPF both | 1 | 5.1198 | 536.3 | 109.7 | 1031.2 | 24.18 | 340.9 | 75.8% | 698.8 |
| hybrid-attn | 1 | 5.1129 | 537.1 | 108.8 | 1029.0 | 24.18 | 328.1 | 75.2% | 692.3 |

| Candidate vs | Round | Timed speedup | All 200 speedup | s saved/update | s saved over 200 | Peak Δ GiB |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 1.0014× | 1.0022× | +0.0070 | +2.2 | +0.001 |
| cuEq | 1 | 1.0189× | 1.0251× | +0.0967 | +25.8 | -0.016 |
| Native | 1 | 1.3421× | 1.3474× | +1.7492 | +357.5 | +0.001 |

Timed updates 221–400 include input waits. The full 200 include the first 20 warmup updates. Ratios above 1 favor the candidate. Peak allocation is the maximum over ranks. A positive peak change means more memory.
Timed watts and activity average time-weighted rank readings. Active seconds estimate kernel activity per GPU, including collective waits.
One matched round is exploratory.

### Timing tails and training agreement

| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | Max gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 4.693 | 8.687 | 1.244620 | 0.000000 | 0.000000 | 1.106264 |
| cuEq | 1 | 4.791 | 8.352 | 1.244531 | 0.003549 | 0.049331 | 1.107374 |
| hybrid-attn | 1 | 4.613 | 9.157 | 1.244220 | 0.003417 | 0.075289 | 1.130904 |

Nearest-rank percentiles use the slowest rank on updates 221–400. Loss gaps compare the same update against TPF both across all 200. Gradient norms are measured before clipping.

### Board readings during timed updates

| Arm | Round | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---:|---:|---:|---:|---:|---:|
| TPF both | 1 | 541.1 | 579.7 | 1,645 / 3,672 | 21.3% | 35.0% |
| cuEq | 1 | 529.6 | 573.1 | 1,567 / 3,736 | 20.1% | 29.7% |
| hybrid-attn | 1 | 532.1 | 578.2 | 1,585 / 3,664 | 24.6% | 27.4% |

The last two columns use only readings at 100% reported GPU activity. Samples are pooled across ranks and can miss short peaks.

### Round 1 validation · 1 evaluation seed

| Metric | Eligible targets | TPF both | Candidate | Change |
|---|---:|---:|---:|---:|
| Weighted selection | — | 0.889499 | 0.886744 | -0.002754 |
| dockq_protein_protein_w | 1 | 0.950967 | 0.950776 | -0.000191 |
| gdt_ts | 4 | 0.909081 | 0.911823 | +0.002743 |
| lddt_inter_protein_ligand | 1 | 0.858357 | 0.862296 | +0.003939 |
| lddt_inter_protein_protein | 1 | 0.954580 | 0.946328 | -0.008252 |
| lddt_intra_complex | 3 | 0.943773 | 0.942536 | -0.001238 |
| lddt_intra_dna | 1 | 0.772029 | 0.768745 | -0.003284 |
| lddt_intra_protein | 1 | 0.985959 | 0.982176 | -0.003782 |
| lddt_intra_rna | 1 | 0.952730 | 0.951666 | -0.001064 |
| rasa | 1 | 0.543375 | 0.544488 | +0.001113 |
| rmsd | 4 | 1.048422 | 1.030991 | -0.017431 |

Changes subtract TPF both from the candidate. Lower RMSD is better. Four targets screen for regressions. They cannot establish equivalence.
