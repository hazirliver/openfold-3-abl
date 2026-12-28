# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +6.21% | +0.000 | +0.00115 |
| Triton | -1.90% | +0.000 | +0.00087 |
| cuEq | -5.02% | -0.018 | +0.00049 |
| TPF attention | -2.98% | +0.000 | +0.00094 |
| TPF multiply | +1.31% | +0.000 | +0.00011 |
| TPF both | -4.25% | +0.000 | -0.00216 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.0115 | 1.0000× | 342.8 | 24.18 | 0 | 1.107 |
| Triton | 1 | 7.4000 | 1.0826× | 371.1 | 24.18 | 0.071888 | 1.129 |
| cuEq | 1 | 7.1643 | 1.1182× | 383.3 | 24.20 | 0.060447 | 1.109 |
| TPF attention | 1 | 7.3182 | 1.0947× | 375.2 | 24.18 | 0.072982 | 1.125 |
| TPF multiply | 1 | 7.6416 | 1.0484× | 359.3 | 24.18 | 0.093002 | 1.119 |
| TPF both | 1 | 7.2224 | 1.1093× | 380.2 | 24.18 | 0.064135 | 1.096 |
| torch.compile | 1 | 7.5431 | 1.0621× | 364.0 | 24.18 | 0.11432 | 1.09 |

## Candidate evidence

Candidate torch.compile · 2 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/layers/triangular_attention.py`
Changed file `openfold3/core/model/layers/triangular_multiplicative_update.py`

First-batch calls to openfold3.core.model.layers.triangular_attention:TriangleAttention.forward on rank zero by round were [376].

First-batch calls to openfold3.core.model.layers.triangular_multiplicative_update:TriangleMultiplicativeUpdate.forward on rank zero by round were [376].

## Native triangle forwards with torch.compile

Default Inductor settings on attention and multiplication only. Cold times include compilation and normal training. Timed updates include any later compilation. Counts show the range across ranks after 20 updates and the maximum additional graphs through update 200.

| Arm | Round | First update s | First 20 s | All 200 s | Graphs | Generated kernels | Later graphs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 14.21 | 160.07 | 1602.12 | – | – | – |
| Triton | 1 | 26.75 | 159.21 | 1491.18 | – | – | – |
| cuEq | 1 | 22.39 | 147.62 | 1437.09 | – | – | – |
| TPF attention | 1 | 11.95 | 141.97 | 1459.22 | – | – | – |
| TPF multiply | 1 | 12.79 | 148.89 | 1524.34 | – | – | – |
| TPF both | 1 | 11.79 | 135.91 | 1435.92 | – | – | – |
| torch.compile | 1 | 105.70 | 236.39 | 1594.13 | 16–16 | 324–324 | 0 |

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Triton | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| TPF attention | 1 | 360 / 16 | 0 / 0 |
| TPF multiply | 1 | 0 / 0 | 360 / 16 |
| TPF both | 1 | 360 / 16 | 360 / 16 |
| torch.compile | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94548 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94500 | -0.00048 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94535 | -0.00013 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94671 | +0.00123 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94511 | -0.00037 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94487 | -0.00061 | single target |
| dockq_protein_protein_w | 1 | torch.compile | 0.94597 | +0.00049 | single target |
| gdt_ts | 4 | Native | 0.91444 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91213 | -0.00231 | -0.00577, +0.00049 |
| gdt_ts | 4 | cuEq | 0.91350 | -0.00094 | -0.00382, +0.00089 |
| gdt_ts | 4 | TPF attention | 0.91240 | -0.00203 | -0.00643, +0.00077 |
| gdt_ts | 4 | TPF multiply | 0.91531 | +0.00087 | -0.00115, +0.00225 |
| gdt_ts | 4 | TPF both | 0.91353 | -0.00091 | -0.00180, +0.00004 |
| gdt_ts | 4 | torch.compile | 0.91542 | +0.00098 | -0.00033, +0.00241 |
| lddt_inter_protein_ligand | 1 | Native | 0.86403 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86290 | -0.00113 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86761 | +0.00358 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.86744 | +0.00340 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.87195 | +0.00791 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.87519 | +0.01115 | single target |
| lddt_inter_protein_ligand | 1 | torch.compile | 0.87012 | +0.00609 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95000 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94968 | -0.00032 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94977 | -0.00023 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94803 | -0.00197 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94681 | -0.00319 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95627 | +0.00628 | single target |
| lddt_inter_protein_protein | 1 | torch.compile | 0.95144 | +0.00144 | single target |
| lddt_intra_complex | 3 | Native | 0.94440 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94479 | +0.00038 | -0.00061, +0.00154 |
| lddt_intra_complex | 3 | cuEq | 0.94458 | +0.00017 | -0.00036, +0.00114 |
| lddt_intra_complex | 3 | TPF attention | 0.94525 | +0.00084 | -0.00005, +0.00154 |
| lddt_intra_complex | 3 | TPF multiply | 0.94476 | +0.00036 | -0.00045, +0.00113 |
| lddt_intra_complex | 3 | TPF both | 0.94516 | +0.00075 | -0.00039, +0.00161 |
| lddt_intra_complex | 3 | torch.compile | 0.94523 | +0.00082 | -0.00001, +0.00208 |
| lddt_intra_dna | 1 | Native | 0.76672 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76588 | -0.00084 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76733 | +0.00061 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76688 | +0.00016 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76762 | +0.00090 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76679 | +0.00007 | single target |
| lddt_intra_dna | 1 | torch.compile | 0.76569 | -0.00103 | single target |
| lddt_intra_protein | 1 | Native | 0.98175 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98354 | +0.00178 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98305 | +0.00130 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98337 | +0.00161 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98285 | +0.00110 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98318 | +0.00142 | single target |
| lddt_intra_protein | 1 | torch.compile | 0.98403 | +0.00227 | single target |
| lddt_intra_rna | 1 | Native | 0.95685 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95818 | +0.00133 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95643 | -0.00041 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95680 | -0.00005 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95866 | +0.00181 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95868 | +0.00183 | single target |
| lddt_intra_rna | 1 | torch.compile | 0.95685 | +0.00000 | single target |
| rasa | 1 | Native | 0.54259 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54118 | -0.00141 | single target |
| rasa | 1 | cuEq | 0.54256 | -0.00004 | single target |
| rasa | 1 | TPF attention | 0.54154 | -0.00105 | single target |
| rasa | 1 | TPF multiply | 0.54392 | +0.00133 | single target |
| rasa | 1 | TPF both | 0.53952 | -0.00308 | single target |
| rasa | 1 | torch.compile | 0.53866 | -0.00394 | single target |
| rmsd | 4 | Native | 1.01877 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.03261 | +0.01384 | -0.00103, +0.02871 |
| rmsd | 4 | cuEq | 1.02882 | +0.01006 | -0.00823, +0.03533 |
| rmsd | 4 | TPF attention | 1.02560 | +0.00684 | -0.01379, +0.03372 |
| rmsd | 4 | TPF multiply | 1.01455 | -0.00421 | -0.01896, +0.01385 |
| rmsd | 4 | TPF both | 1.01973 | +0.00097 | -0.01325, +0.01591 |
| rmsd | 4 | torch.compile | 1.01419 | -0.00458 | -0.01075, +0.00194 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24364 | 372.1 | 83.2 | 42.8 | 24.27 | 1980 | 2619 | 68 | 0.0 | 5.9 |
| native-1 | timed | 23896 | 368.7 | 82.9 | 38.0 | 26.31 | 1980 | 2619 | 68 | 0.0 | 3.4 |
| triton-1 | warmup | 19085 | 306.6 | 74.7 | 26.0 | 22.69 | 1980 | 2619 | 66 | 0.0 | 3.7 |
| triton-1 | timed | 18177 | 307.2 | 81.9 | 26.1 | 26.14 | 1980 | 2619 | 68 | 0.0 | 5.9 |
| cueq-1 | warmup | 16150 | 278.1 | 70.6 | 23.2 | 22.58 | 1980 | 2619 | 65 | 0.0 | 13.1 |
| cueq-1 | timed | 15805 | 276.0 | 78.9 | 23.2 | 26.13 | 1980 | 2619 | 67 | 0.0 | 6.0 |
| turboatt-1 | warmup | 18119 | 321.8 | 75.5 | 27.3 | 24.69 | 1980 | 2619 | 67 | 0.0 | 9.7 |
| turboatt-1 | timed | 18111 | 307.9 | 80.2 | 28.2 | 26.40 | 1980 | 2619 | 67 | 0.0 | 5.4 |
| turbomul-1 | warmup | 21609 | 364.1 | 79.4 | 38.3 | 24.34 | 1980 | 2619 | 68 | 0.0 | 7.3 |
| turbomul-1 | timed | 21466 | 352.9 | 83.0 | 36.5 | 26.29 | 1980 | 2619 | 69 | 0.0 | 5.7 |
| turbo-1 | warmup | 15373 | 279.6 | 73.4 | 22.8 | 24.65 | 1980 | 2619 | 66 | 0.0 | 10.2 |
| turbo-1 | timed | 15718 | 273.3 | 78.5 | 23.5 | 26.41 | 1980 | 2619 | 66 | 0.0 | 6.7 |
| candidate-1 | warmup | 26125 | 277.6 | 53.7 | 21.7 | 20.19 | 1980 | 2619 | 67 | 0.0 | 7.5 |
| candidate-1 | timed | 20507 | 342.6 | 83.3 | 31.0 | 26.31 | 1980 | 2619 | 69 | 0.0 | 7.4 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 23896 | 82.9 | 9.8 | 147.9 | 0.17 | 0.23 |
| triton-1 | 0 | 18177 | 81.9 | 9.9 | 147.9 | 0.01 | 0.14 |
| cueq-1 | 0 | 15805 | 78.9 | 9.9 | 148.7 | 0.19 | 0.23 |
| turboatt-1 | 0 | 18111 | 80.2 | 9.9 | 148.9 | 0.01 | 0.14 |
| turbomul-1 | 0 | 21466 | 83.0 | 9.8 | 148.9 | 0.18 | 0.23 |
| turbo-1 | 0 | 15718 | 78.5 | 9.9 | 149.1 | 0.02 | 0.14 |
| candidate-1 | 0 | 20507 | 83.3 | 9.8 | 157.0 | 0.00 | 0.23 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -14.18% | +16.52% |
| Triton | +12.82% | -11.36% |
| cuEq | +29.75% | -22.93% |
| TPF attention | +13.23% | -11.68% |
| TPF multiply | -4.47% | +4.68% |
| TPF both | +30.47% | -23.35% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)


## Separate diagnostic replays

One rank per node. Five EMA-to-EMA intervals, 233–237. Host synchronization and launches can overlap GPU work. Idle gaps mean no recorded GPU activity. Replay durations include instrumentation. Only clean runs contribute throughput.

![Nsight](replay.svg)

| Arm | Node | ms/update | Busy % | Idle ms | Input gap ms | NCCL alone ms | NCCL overlap ms | Sync ms | Launch API ms | Launch calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0 | 8202.32 | 64.36 | 2923.51 | 919.68 | 9.53 | 0.00 | 541.26 | 2412.75 | 179138 |
| torch.compile | 0 | 7629.62 | 55.88 | 3365.88 | 1111.79 | 217.76 | 0.00 | 631.78 | 1430.29 | 167209 |

## Largest kernels

Python phase markers covered 68.3%–68.6% of recorded device activities. The ranking includes all recorded kernels clipped to the five-step window.

Summed work per sampled rank and update, including concurrent launches. A missing symbol can reflect fusion or renaming. The table includes both extremes of the change in attributed time.

| Kernel · symbol hash | Native ms | Candidate ms | Δ ms |
|---|---:|---:|---:|
| elementwise_kernel · 5cc60e65 | 928.716 | 16.233 | -912.483 |
| triton_red_fused__softmax__unsafe_view_add_exp_mul_permute_prepare_softmax_online_sub_unsqueeze_view_5 · bd8bebd9 | 0.000 | 578.345 | +578.345 |
| vectorized_layer_norm_kernel · 1eb555b4 | 495.690 | 203.717 | -291.973 |
| elementwise_kernel · b6bd650f | 414.334 | 218.314 | -196.020 |
| elementwise_kernel · 0fc33ee9 | 240.502 | 71.401 | -169.101 |
| triton_red_fused__softmax__unsafe_view_add_exp_mul_permute_prepare_softmax_online_sub_unsqueeze_view_6 · 296e081d | 0.000 | 238.450 | +238.450 |
| ncclDevKernel_AllReduce_Sum_f32_RING_LL · b740b2eb | 8.289 | 216.632 | +208.343 |
| unrolled_elementwise_kernel · 4f807c08 | 188.297 | 88.556 | -99.741 |
| softmax_warp_forward · 6f5b15df | 179.353 | 0.044 | -179.310 |
| triton_poi_fused__softmax_backward_data_clone_copy_permute_squeeze_view_8 · 4941b89e | 0.000 | 171.196 | +171.196 |
| vectorized_elementwise_kernel · 6d64df32 | 170.974 | 106.148 | -64.826 |
| vectorized_elementwise_kernel · b5355c23 | 162.949 | 49.935 | -113.014 |

## Diagnostic differences

These intervals overlap. A larger NCCL interval can include time waiting for a peer. Use the original traces to investigate before assigning a cause.

| Interval | Candidate minus native, ms/update |
|---|---:|
| Idle gaps | +442.37 |
| Input waits in idle gaps | +192.11 |
| NCCL alone | +208.23 |
| NCCL overlapping other GPU activity | +0.00 |
| Host CUDA synchronization | +90.52 |
| Host runtime launch APIs | -982.46 |
