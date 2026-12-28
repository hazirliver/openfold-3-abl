# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +34.51% | +0.018 | +0.00033 |
| cuEq | +1.45% | +0.000 | -0.00051 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7888 | 1.0000× | 404.5 | 24.18 | 0 | 1.107 |
| cuEq | 1 | 5.1203 | 1.3259× | 536.3 | 24.20 | 0.015953 | 1.147 |
| grad-loop | 1 | 5.0471 | 1.3451× | 544.1 | 24.20 | 0.03975 | 1.094 |

## Candidate evidence

Candidate grad-loop · 2 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/utils/exponential_moving_average.py`
Changed file `openfold3/core/utils/grad_manager.py`

First-batch calls to openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale on rank zero by round were [1].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| grad-loop | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.91546 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94586 | +0.03041 | single target |
| dockq_protein_protein_w | 1 | grad-loop | 0.94498 | +0.02952 | single target |
| gdt_ts | 4 | Native | 0.91398 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91497 | +0.00099 | +0.00029, +0.00171 |
| gdt_ts | 4 | grad-loop | 0.91540 | +0.00142 | -0.00133, +0.00516 |
| lddt_inter_protein_ligand | 1 | Native | 0.86548 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.87138 | +0.00590 | single target |
| lddt_inter_protein_ligand | 1 | grad-loop | 0.86141 | -0.00407 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94901 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94786 | -0.00115 | single target |
| lddt_inter_protein_protein | 1 | grad-loop | 0.94920 | +0.00019 | single target |
| lddt_intra_complex | 3 | Native | 0.94428 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94515 | +0.00087 | +0.00033, +0.00114 |
| lddt_intra_complex | 3 | grad-loop | 0.94506 | +0.00078 | -0.00025, +0.00196 |
| lddt_intra_dna | 1 | Native | 0.76440 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76559 | +0.00118 | single target |
| lddt_intra_dna | 1 | grad-loop | 0.76598 | +0.00158 | single target |
| lddt_intra_protein | 1 | Native | 0.98246 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98355 | +0.00109 | single target |
| lddt_intra_protein | 1 | grad-loop | 0.98433 | +0.00187 | single target |
| lddt_intra_rna | 1 | Native | 0.95613 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95695 | +0.00082 | single target |
| lddt_intra_rna | 1 | grad-loop | 0.95575 | -0.00038 | single target |
| rasa | 1 | Native | 0.53766 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.53679 | -0.00087 | single target |
| rasa | 1 | grad-loop | 0.54024 | +0.00258 | single target |
| rmsd | 4 | Native | 1.02052 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.01346 | -0.00707 | -0.01427, -0.00088 |
| rmsd | 4 | grad-loop | 1.01851 | -0.00202 | -0.02265, +0.02290 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23639 | 381.7 | 80.0 | 41.8 | 24.21 | 1980 | 2619 | 66 | 0.0 | 8.6 |
| native-1 | timed | 22488 | 414.3 | 84.3 | 48.5 | 26.31 | 1980 | 2619 | 67 | 0.0 | 2.6 |
| cueq-1 | warmup | 14423 | 310.1 | 66.3 | 28.8 | 22.19 | 1980 | 2619 | 65 | 0.0 | 8.6 |
| cueq-1 | timed | 13612 | 331.9 | 75.2 | 31.3 | 26.15 | 1980 | 2619 | 65 | 0.0 | 5.4 |
| candidate-1 | warmup | 14148 | 316.3 | 63.8 | 28.7 | 22.12 | 1980 | 2619 | 65 | 0.0 | 7.6 |
| candidate-1 | timed | 13533 | 335.7 | 76.7 | 31.6 | 26.14 | 1980 | 2619 | 65 | 0.0 | 7.6 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22488 | 84.3 | 10.3 | 150.7 | 0.00 | 0.14 |
| cueq-1 | 0 | 13612 | 75.2 | 11.5 | 152.2 | 0.01 | 0.14 |
| candidate-1 | 0 | 13533 | 76.7 | 11.6 | 152.9 | 0.27 | 0.28 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -39.82% | +66.16% |
| cuEq | -0.57% | +0.58% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
