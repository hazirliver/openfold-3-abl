# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank. Both TurboPairFormer arms use the same hybrid attention, ordered BF16 normalization and compiled loss. The candidate batches gradient and EMA updates. Chunk heights matched for all 1,600 rank and update pairs, with 51,200 compiled calls each and one graph per rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +206.93% | -20.036 | -0.00109 |
| Compiled stack | +2.22% | +0.000 | -0.00210 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5780 | 1.0000× | 147.3 | 69.12 | 0 | 0.9919 |
| Compiled stack | 1 | 10.1837 | 3.0026× | 442.4 | 49.08 | 0.041247 | 1.053 |
| Grad + EMA | 1 | 9.9627 | 3.0693× | 452.2 | 49.08 | 0.023404 | 1.012 |

## Candidate evidence

Candidate Grad + EMA · 2 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/utils/exponential_moving_average.py`
Changed file `openfold3/core/utils/grad_manager.py`

First-batch calls to openfold3.core.loss.diffusion:_prepare_lddt_reuse on rank zero by round were [1].

First-batch calls to openfold3.core.loss.diffusion:_compiled_lddt_chunk on rank zero by round were [32].

First-batch calls to openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale on rank zero by round were [1].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Compiled stack | 1 | 360 / 0 | 360 / 16 |
| Grad + EMA | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.91671 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Compiled stack | 0.91695 | +0.00024 | single target |
| dockq_protein_protein_w | 1 | Grad + EMA | 0.94639 | +0.02967 | single target |
| gdt_ts | 4 | Native | 0.91593 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Compiled stack | 0.91588 | -0.00005 | -0.00103, +0.00108 |
| gdt_ts | 4 | Grad + EMA | 0.91375 | -0.00218 | -0.00634, +0.00034 |
| lddt_inter_protein_ligand | 1 | Native | 0.86345 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Compiled stack | 0.86875 | +0.00530 | single target |
| lddt_inter_protein_ligand | 1 | Grad + EMA | 0.85745 | -0.00600 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94940 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Compiled stack | 0.95424 | +0.00484 | single target |
| lddt_inter_protein_protein | 1 | Grad + EMA | 0.94774 | -0.00166 | single target |
| lddt_intra_complex | 3 | Native | 0.94505 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Compiled stack | 0.94535 | +0.00030 | -0.00060, +0.00203 |
| lddt_intra_complex | 3 | Grad + EMA | 0.94495 | -0.00010 | -0.00091, +0.00049 |
| lddt_intra_dna | 1 | Native | 0.76462 | +0.00000 | single target |
| lddt_intra_dna | 1 | Compiled stack | 0.76802 | +0.00341 | single target |
| lddt_intra_dna | 1 | Grad + EMA | 0.76899 | +0.00438 | single target |
| lddt_intra_protein | 1 | Native | 0.98335 | +0.00000 | single target |
| lddt_intra_protein | 1 | Compiled stack | 0.98273 | -0.00062 | single target |
| lddt_intra_protein | 1 | Grad + EMA | 0.98367 | +0.00031 | single target |
| lddt_intra_rna | 1 | Native | 0.95804 | +0.00000 | single target |
| lddt_intra_rna | 1 | Compiled stack | 0.95681 | -0.00123 | single target |
| lddt_intra_rna | 1 | Grad + EMA | 0.95675 | -0.00129 | single target |
| rasa | 1 | Native | 0.54467 | +0.00000 | single target |
| rasa | 1 | Compiled stack | 0.53957 | -0.00509 | single target |
| rasa | 1 | Grad + EMA | 0.54492 | +0.00026 | single target |
| rmsd | 4 | Native | 1.00867 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Compiled stack | 1.00814 | -0.00053 | -0.00394, +0.00237 |
| rmsd | 4 | Grad + EMA | 1.02259 | +0.01392 | -0.00552, +0.04699 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 126341 | 486.9 | 95.5 | 64.6 | 76.81 | 1980 | 2619 | 70 | 0.0 | 2.4 |
| native-1 | timed | 120717 | 493.9 | 96.9 | 66.9 | 79.04 | 1980 | 2619 | 66 | 0.0 | 0.5 |
| turbo-1 | warmup | 43733 | 389.9 | 65.4 | 38.8 | 44.42 | 1980 | 2619 | 66 | 0.0 | 2.5 |
| turbo-1 | timed | 39666 | 485.8 | 89.4 | 53.8 | 50.30 | 1980 | 2619 | 72 | 0.0 | 0.9 |
| candidate-1 | warmup | 43649 | 399.2 | 67.5 | 41.1 | 44.33 | 1980 | 2619 | 70 | 0.0 | 2.4 |
| candidate-1 | timed | 39443 | 495.4 | 91.0 | 55.0 | 50.30 | 1980 | 2619 | 73 | 0.0 | 1.3 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 120717 | 96.9 | 7.7 | 151.1 | 0.05 | 0.18 |
| turbo-1 | 0 | 39666 | 89.4 | 10.0 | 158.1 | 0.00 | 0.14 |
| candidate-1 | 0 | 39443 | 91.0 | 10.1 | 158.3 | 0.01 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -67.33% | +206.05% |
| Compiled stack | -0.56% | +0.56% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 0.
