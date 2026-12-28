# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank. All arms use the same bounded archive reader.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +48.69% | +0.123 | +0.00147 |
| cuEq | +4.67% | +0.105 | +0.00064 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7701 | 1.0000× | 405.6 | 24.18 | 0 | 1.106 |
| cuEq | 1 | 4.7657 | 1.4206× | 576.2 | 24.20 | 0.067784 | 1.132 |
| graph-loop | 1 | 4.5531 | 1.4869× | 603.1 | 24.30 | 0.070095 | 1.132 |

## Candidate evidence

Candidate graph-loop · 3 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/structure/diffusion_module.py`
Changed file `openfold3/core/utils/exponential_moving_average.py`
Changed file `openfold3/core/utils/grad_manager.py`

First-batch calls to openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale on rank zero by round were [1].

First-batch calls to openfold3.core.model.structure.diffusion_module:_TokenReplay.run on rank zero by round were [20].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| graph-loop | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94647 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94465 | -0.00182 | single target |
| dockq_protein_protein_w | 1 | graph-loop | 0.94695 | +0.00048 | single target |
| gdt_ts | 4 | Native | 0.91344 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91388 | +0.00045 | -0.00157, +0.00329 |
| gdt_ts | 4 | graph-loop | 0.91400 | +0.00057 | -0.00086, +0.00232 |
| lddt_inter_protein_ligand | 1 | Native | 0.86333 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86432 | +0.00099 | single target |
| lddt_inter_protein_ligand | 1 | graph-loop | 0.86886 | +0.00553 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95138 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95190 | +0.00052 | single target |
| lddt_inter_protein_protein | 1 | graph-loop | 0.95324 | +0.00186 | single target |
| lddt_intra_complex | 3 | Native | 0.94449 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94476 | +0.00027 | +0.00009, +0.00042 |
| lddt_intra_complex | 3 | graph-loop | 0.94444 | -0.00005 | -0.00059, +0.00024 |
| lddt_intra_dna | 1 | Native | 0.76533 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76718 | +0.00185 | single target |
| lddt_intra_dna | 1 | graph-loop | 0.76638 | +0.00105 | single target |
| lddt_intra_protein | 1 | Native | 0.98254 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98290 | +0.00037 | single target |
| lddt_intra_protein | 1 | graph-loop | 0.98215 | -0.00039 | single target |
| lddt_intra_rna | 1 | Native | 0.95671 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95904 | +0.00233 | single target |
| lddt_intra_rna | 1 | graph-loop | 0.95696 | +0.00025 | single target |
| rasa | 1 | Native | 0.53975 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.53923 | -0.00052 | single target |
| rasa | 1 | graph-loop | 0.54226 | +0.00251 | single target |
| rmsd | 4 | Native | 1.02186 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02776 | +0.00590 | -0.00362, +0.01542 |
| rmsd | 4 | graph-loop | 1.02311 | +0.00125 | -0.00082, +0.00333 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23816 | 403.0 | 82.1 | 45.2 | 24.32 | 1980 | 2619 | 68 | 0.0 | 7.1 |
| native-1 | timed | 22776 | 414.5 | 82.1 | 45.2 | 26.31 | 1980 | 2619 | 69 | 0.0 | 1.5 |
| cueq-1 | warmup | 14636 | 315.3 | 64.9 | 29.6 | 22.38 | 1980 | 2619 | 66 | 0.0 | 10.0 |
| cueq-1 | timed | 13459 | 356.8 | 75.1 | 33.6 | 26.14 | 1980 | 2619 | 67 | 0.0 | 4.8 |
| candidate-1 | warmup | 14043 | 326.9 | 67.6 | 30.2 | 22.49 | 1980 | 2619 | 68 | 0.0 | 5.4 |
| candidate-1 | timed | 13248 | 365.0 | 80.7 | 34.5 | 26.43 | 1980 | 2619 | 68 | 0.0 | 6.3 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22776 | 82.1 | 10.0 | 148.3 | 0.01 | 0.15 |
| cueq-1 | 0 | 13459 | 75.1 | 11.5 | 150.0 | 0.01 | 0.15 |
| candidate-1 | 0 | 13248 | 80.7 | 11.7 | 149.8 | 0.48 | 0.30 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -41.83% | +71.91% |
| cuEq | -1.56% | +1.59% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
