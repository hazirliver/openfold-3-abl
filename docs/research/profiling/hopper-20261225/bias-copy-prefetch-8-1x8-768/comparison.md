# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +167.01% | -9.442 | +0.00002 |
| Hybrid attention | +1.30% | +0.000 | -0.00152 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5725 | 1.0000× | 147.4 | 69.12 | 0 | 1.014 |
| Hybrid attention | 1 | 11.5993 | 2.6357× | 388.4 | 59.68 | 0.028777 | 0.9805 |
| bias-copy | 1 | 11.4499 | 2.6701× | 393.5 | 59.68 | 0.042885 | 1.028 |

## Candidate evidence

Candidate bias-copy · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/primitives/attention.py`

First-batch calls to openfold3.core.model.primitives.attention:_contiguous_shared_bias on rank zero by round were [48].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid attention | 1 | 360 / 0 | 360 / 16 |
| bias-copy | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.91650 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid attention | 0.94507 | +0.02856 | single target |
| dockq_protein_protein_w | 1 | bias-copy | 0.91733 | +0.00082 | single target |
| gdt_ts | 4 | Native | 0.91483 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid attention | 0.91607 | +0.00123 | +0.00035, +0.00212 |
| gdt_ts | 4 | bias-copy | 0.91570 | +0.00087 | +0.00023, +0.00152 |
| lddt_inter_protein_ligand | 1 | Native | 0.86475 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid attention | 0.86793 | +0.00319 | single target |
| lddt_inter_protein_ligand | 1 | bias-copy | 0.87094 | +0.00620 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94815 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid attention | 0.95181 | +0.00367 | single target |
| lddt_inter_protein_protein | 1 | bias-copy | 0.94705 | -0.00109 | single target |
| lddt_intra_complex | 3 | Native | 0.94421 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid attention | 0.94535 | +0.00113 | +0.00006, +0.00264 |
| lddt_intra_complex | 3 | bias-copy | 0.94405 | -0.00016 | -0.00025, -0.00009 |
| lddt_intra_dna | 1 | Native | 0.76600 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid attention | 0.76745 | +0.00145 | single target |
| lddt_intra_dna | 1 | bias-copy | 0.76791 | +0.00191 | single target |
| lddt_intra_protein | 1 | Native | 0.98118 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid attention | 0.98372 | +0.00254 | single target |
| lddt_intra_protein | 1 | bias-copy | 0.98074 | -0.00044 | single target |
| lddt_intra_rna | 1 | Native | 0.95705 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid attention | 0.95722 | +0.00017 | single target |
| lddt_intra_rna | 1 | bias-copy | 0.95733 | +0.00028 | single target |
| rasa | 1 | Native | 0.54250 | +0.00000 | single target |
| rasa | 1 | Hybrid attention | 0.53839 | -0.00412 | single target |
| rasa | 1 | bias-copy | 0.53836 | -0.00415 | single target |
| rmsd | 4 | Native | 1.01582 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid attention | 1.00624 | -0.00958 | -0.01366, -0.00415 |
| rmsd | 4 | bias-copy | 1.00627 | -0.00955 | -0.01813, -0.00188 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 127315 | 491.5 | 95.5 | 65.0 | 76.83 | 1980 | 2619 | 70 | 0.0 | 2.0 |
| native-1 | timed | 121868 | 498.3 | 96.7 | 66.7 | 79.04 | 1980 | 2619 | 71 | 0.0 | 0.4 |
| turbo-1 | warmup | 46561 | 466.3 | 88.3 | 49.9 | 48.03 | 1980 | 2619 | 70 | 0.0 | 6.0 |
| turbo-1 | timed | 44642 | 481.9 | 91.7 | 53.6 | 56.28 | 1980 | 2619 | 72 | 0.0 | 1.3 |
| candidate-1 | warmup | 46032 | 463.0 | 88.7 | 49.5 | 47.98 | 1980 | 2619 | 71 | 0.0 | 6.3 |
| candidate-1 | timed | 44053 | 481.8 | 91.3 | 52.9 | 56.20 | 1980 | 2619 | 72 | 0.0 | 1.2 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 121868 | 96.7 | 7.7 | 150.9 | 0.05 | 0.17 |
| turbo-1 | 0 | 44642 | 91.7 | 9.6 | 153.9 | 0.12 | 0.20 |
| candidate-1 | 0 | 44053 | 91.3 | 9.7 | 154.7 | 0.12 | 0.20 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -63.85% | +176.64% |
| Hybrid attention | -1.32% | +1.34% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
