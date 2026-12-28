# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +12.17% | +0.000 | +0.00143 |
| TPF both | +0.15% | +0.000 | +0.00072 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.8658 | 1.0000× | 349.1 | 24.18 | 0 | 1.127 |
| TPF both | 1 | 7.0228 | 1.1200× | 391.0 | 24.18 | 0.042511 | 1.105 |
| packed-qkv | 1 | 7.0124 | 1.1217× | 391.6 | 24.18 | 0.049552 | 1.101 |

## Candidate evidence

Candidate packed-qkv · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/layers/triangular_attention.py`

First-batch calls to openfold3.core.model.layers.triangular_attention:PackedTriangleAttention._packed_qkv on rank zero by round were [328].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| TPF both | 1 | 360 / 16 | 360 / 16 |
| packed-qkv | 1 | 360 / 16 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94848 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.95057 | +0.00209 | single target |
| dockq_protein_protein_w | 1 | packed-qkv | 0.95075 | +0.00227 | single target |
| gdt_ts | 4 | Native | 0.91238 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | TPF both | 0.91134 | -0.00104 | -0.00432, +0.00111 |
| gdt_ts | 4 | packed-qkv | 0.91345 | +0.00108 | +0.00030, +0.00180 |
| lddt_inter_protein_ligand | 1 | Native | 0.85720 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.85322 | -0.00399 | single target |
| lddt_inter_protein_ligand | 1 | packed-qkv | 0.86902 | +0.01182 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95195 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95335 | +0.00140 | single target |
| lddt_inter_protein_protein | 1 | packed-qkv | 0.95170 | -0.00025 | single target |
| lddt_intra_complex | 3 | Native | 0.94379 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | TPF both | 0.94383 | +0.00003 | -0.00004, +0.00015 |
| lddt_intra_complex | 3 | packed-qkv | 0.94344 | -0.00036 | -0.00051, -0.00008 |
| lddt_intra_dna | 1 | Native | 0.76883 | +0.00000 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76874 | -0.00010 | single target |
| lddt_intra_dna | 1 | packed-qkv | 0.76927 | +0.00044 | single target |
| lddt_intra_protein | 1 | Native | 0.98642 | +0.00000 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98630 | -0.00013 | single target |
| lddt_intra_protein | 1 | packed-qkv | 0.98617 | -0.00026 | single target |
| lddt_intra_rna | 1 | Native | 0.95175 | +0.00000 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95184 | +0.00009 | single target |
| lddt_intra_rna | 1 | packed-qkv | 0.95074 | -0.00100 | single target |
| rasa | 1 | Native | 0.54549 | +0.00000 | single target |
| rasa | 1 | TPF both | 0.55252 | +0.00703 | single target |
| rasa | 1 | packed-qkv | 0.54752 | +0.00204 | single target |
| rmsd | 4 | Native | 1.03946 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | TPF both | 1.03817 | -0.00129 | -0.00407, +0.00196 |
| rmsd | 4 | packed-qkv | 1.03153 | -0.00793 | -0.01775, +0.00148 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23538 | 380.6 | 80.3 | 38.8 | 24.33 | 1980 | 2619 | 53 | 0.0 | 4.4 |
| native-1 | timed | 23086 | 367.9 | 84.3 | 39.9 | 26.31 | 1980 | 2619 | 55 | 0.0 | 2.1 |
| turbo-1 | warmup | 14729 | 275.2 | 72.6 | 24.0 | 24.66 | 1980 | 2619 | 48 | 0.0 | 13.2 |
| turbo-1 | timed | 14870 | 267.8 | 78.5 | 23.9 | 26.41 | 1980 | 2619 | 50 | 0.0 | 5.9 |
| candidate-1 | warmup | 14696 | 275.6 | 75.3 | 29.2 | 24.55 | 1980 | 2619 | 49 | 0.0 | 12.9 |
| candidate-1 | timed | 14956 | 265.1 | 79.6 | 25.2 | 26.40 | 1980 | 2619 | 51 | 0.0 | 7.5 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 23086 | 84.3 | 9.8 | 148.3 | 0.18 | 0.23 |
| turbo-1 | 0 | 14870 | 78.5 | 9.9 | 149.4 | 0.00 | 0.15 |
| candidate-1 | 0 | 14956 | 79.6 | 9.9 | 149.4 | 0.20 | 0.24 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -35.22% | +54.37% |
| TPF both | +0.57% | -0.57% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
