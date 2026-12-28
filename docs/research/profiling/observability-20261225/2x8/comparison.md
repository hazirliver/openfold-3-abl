# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +4.93% | +0.000 | -0.00302 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.4028 | 1.0000× | 654.0 | 25.08 | 0 | 1.069 |
| torch.compile | 1 | 8.0083 | 1.0493× | 686.2 | 25.08 | 0.028724 | 1.04 |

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
| Native | 1 | 21.24 | 177.60 | 1690.05 | – | – | – |
| torch.compile | 1 | 116.06 | 254.99 | 1696.44 | 16–16 | 324–324 | 0 |

![Loss](loss.svg)

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94833 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | torch.compile | 0.94867 | +0.00034 | single target |
| gdt_ts | 4 | Native | 0.91141 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | torch.compile | 0.91178 | +0.00038 | -0.00013, +0.00088 |
| lddt_inter_protein_ligand | 1 | Native | 0.84020 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | torch.compile | 0.83890 | -0.00130 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95317 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | torch.compile | 0.94620 | -0.00697 | single target |
| lddt_intra_complex | 3 | Native | 0.94422 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | torch.compile | 0.94286 | -0.00136 | -0.00399, +0.00010 |
| lddt_intra_dna | 1 | Native | 0.76968 | +0.00000 | single target |
| lddt_intra_dna | 1 | torch.compile | 0.76933 | -0.00036 | single target |
| lddt_intra_protein | 1 | Native | 0.98585 | +0.00000 | single target |
| lddt_intra_protein | 1 | torch.compile | 0.98167 | -0.00418 | single target |
| lddt_intra_rna | 1 | Native | 0.95323 | +0.00000 | single target |
| lddt_intra_rna | 1 | torch.compile | 0.95336 | +0.00012 | single target |
| rasa | 1 | Native | 0.55335 | +0.00000 | single target |
| rasa | 1 | torch.compile | 0.55275 | -0.00061 | single target |
| rmsd | 4 | Native | 1.03730 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | torch.compile | 1.03447 | -0.00283 | -0.00619, +0.00025 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 51238 | 359.6 | 83.0 | 36.7 | 24.09 | 1980 | 2619 | 69 | 0.0 | 15.4 |
| native-1 | timed | 49086 | 363.9 | 85.5 | 37.4 | 26.47 | 1980 | 2619 | 71 | 0.0 | 5.4 |
| candidate-1 | warmup | 55228 | 269.9 | 55.5 | 20.8 | 20.27 | 1980 | 2619 | 71 | 0.0 | 10.7 |
| candidate-1 | timed | 42388 | 329.3 | 83.6 | 28.6 | 26.46 | 1980 | 2619 | 73 | 0.0 | 6.6 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 24372 | 85.4 | 9.6 | 147.3 | 0.01 | 0.14 |
| native-1 | 1 | 24714 | 85.7 | 9.7 | 148.5 | 0.01 | 0.15 |
| candidate-1 | 0 | 21008 | 84.6 | 9.8 | 156.1 | 0.00 | 0.22 |
| candidate-1 | 1 | 21380 | 82.7 | 9.9 | 156.4 | 0.00 | 0.24 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -13.65% | +15.80% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)


## Separate diagnostic replays

One rank per node. Five EMA-to-EMA intervals, 233–237. Host synchronization and launches can overlap GPU work. Idle gaps mean no recorded GPU activity. Replay durations include instrumentation. Only clean runs contribute throughput.

![Nsight](replay.svg)

| Arm | Node | ms/update | Busy % | Idle ms | Input gap ms | NCCL alone ms | NCCL overlap ms | Sync ms | Launch API ms | Launch calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0 | 7936.18 | 73.54 | 2099.63 | 67.22 | 750.14 | 0.00 | 1155.09 | 2407.11 | 177243 |
| Native | 1 | 7932.22 | 66.17 | 2683.48 | 538.38 | 48.52 | 0.00 | 528.85 | 2388.79 | 179608 |
| torch.compile | 0 | 7878.55 | 71.90 | 2213.77 | 72.14 | 1804.59 | 0.00 | 2106.27 | 1497.21 | 165313 |
| torch.compile | 1 | 7871.99 | 58.90 | 3235.23 | 968.99 | 655.91 | 0.00 | 1019.93 | 1538.93 | 167678 |

## Largest kernels

Python phase markers covered 67.9%–69.4% of recorded device activities. The ranking includes all recorded kernels clipped to the five-step window.

Summed work per sampled rank and update, including concurrent launches. A missing symbol can reflect fusion or renaming. The table includes both extremes of the change in attributed time.

| Kernel · symbol hash | Native ms | Candidate ms | Δ ms |
|---|---:|---:|---:|
| ncclDevKernel_AllReduce_Sum_f32_TREE_LL · 29375198 | 389.128 | 1125.673 | +736.544 |
| elementwise_kernel · 5cc60e65 | 931.945 | 16.202 | -915.743 |
| triton_red_fused__softmax__unsafe_view_add_exp_mul_permute_prepare_softmax_online_sub_unsqueeze_view_5 · bd8bebd9 | 0.000 | 578.582 | +578.582 |
| vectorized_layer_norm_kernel · 1eb555b4 | 483.710 | 192.365 | -291.345 |
| elementwise_kernel · b6bd650f | 413.952 | 219.305 | -194.647 |
| elementwise_kernel · 0fc33ee9 | 240.377 | 71.212 | -169.165 |
| triton_red_fused__softmax__unsafe_view_add_exp_mul_permute_prepare_softmax_online_sub_unsqueeze_view_6 · 296e081d | 0.000 | 238.161 | +238.161 |
| unrolled_elementwise_kernel · 4f807c08 | 185.824 | 86.595 | -99.230 |
| softmax_warp_forward · 6f5b15df | 180.823 | 0.045 | -180.778 |
| triton_poi_fused__softmax_backward_data_clone_copy_permute_squeeze_view_8 · 4941b89e | 0.000 | 171.108 | +171.108 |
| vectorized_elementwise_kernel · 6d64df32 | 167.950 | 103.195 | -64.755 |
| vectorized_elementwise_kernel · b5355c23 | 162.907 | 49.928 | -112.979 |

## Diagnostic differences

These intervals overlap. A larger NCCL interval can include time waiting for a peer. Use the original traces to investigate before assigning a cause.

| Interval | Candidate minus native, ms/update |
|---|---:|
| Idle gaps | +332.94 |
| Input waits in idle gaps | +217.76 |
| NCCL alone | +830.92 |
| NCCL overlapping other GPU activity | +0.00 |
| Host CUDA synchronization | +721.13 |
| Host runtime launch APIs | -879.88 |
