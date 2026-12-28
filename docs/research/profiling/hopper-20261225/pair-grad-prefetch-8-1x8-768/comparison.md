# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +183.60% | -9.442 | -0.00174 |
| Hybrid attention | +7.24% | +0.000 | +0.00121 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5365 | 1.0000× | 147.5 | 69.12 | 0 | 0.9803 |
| Hybrid attention | 1 | 11.5472 | 2.6445× | 390.2 | 59.68 | 0.016385 | 1.062 |
| pair-grad | 1 | 10.7673 | 2.8360× | 418.4 | 59.68 | 0.032214 | 1.001 |

## Candidate evidence

Candidate pair-grad · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/latent/base_blocks.py`

First-batch calls to openfold3.core.model.latent.base_blocks:_PairLayerNorm._fused on rank zero by round were [492].

First-batch calls to openfold3.core.model.latent.base_blocks:_PairLayerNorm._grad on rank zero by round were [468].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid attention | 1 | 360 / 0 | 360 / 16 |
| pair-grad | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94602 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid attention | 0.91589 | -0.03013 | single target |
| dockq_protein_protein_w | 1 | pair-grad | 0.91720 | -0.02882 | single target |
| gdt_ts | 4 | Native | 0.91617 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid attention | 0.91744 | +0.00127 | -0.00036, +0.00355 |
| gdt_ts | 4 | pair-grad | 0.91642 | +0.00026 | -0.00128, +0.00235 |
| lddt_inter_protein_ligand | 1 | Native | 0.86623 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid attention | 0.86662 | +0.00039 | single target |
| lddt_inter_protein_ligand | 1 | pair-grad | 0.86643 | +0.00019 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95524 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid attention | 0.94489 | -0.01035 | single target |
| lddt_inter_protein_protein | 1 | pair-grad | 0.94860 | -0.00664 | single target |
| lddt_intra_complex | 3 | Native | 0.94519 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid attention | 0.94426 | -0.00093 | -0.00225, -0.00017 |
| lddt_intra_complex | 3 | pair-grad | 0.94478 | -0.00041 | -0.00085, -0.00009 |
| lddt_intra_dna | 1 | Native | 0.76755 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid attention | 0.76837 | +0.00082 | single target |
| lddt_intra_dna | 1 | pair-grad | 0.76641 | -0.00115 | single target |
| lddt_intra_protein | 1 | Native | 0.98322 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid attention | 0.98103 | -0.00219 | single target |
| lddt_intra_protein | 1 | pair-grad | 0.98240 | -0.00082 | single target |
| lddt_intra_rna | 1 | Native | 0.95737 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid attention | 0.95770 | +0.00033 | single target |
| lddt_intra_rna | 1 | pair-grad | 0.95707 | -0.00030 | single target |
| rasa | 1 | Native | 0.54207 | +0.00000 | single target |
| rasa | 1 | Hybrid attention | 0.54233 | +0.00026 | single target |
| rasa | 1 | pair-grad | 0.54383 | +0.00176 | single target |
| rmsd | 4 | Native | 1.00837 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid attention | 0.99531 | -0.01305 | -0.04098, +0.00712 |
| rmsd | 4 | pair-grad | 1.00742 | -0.00094 | -0.01178, +0.00663 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 128081 | 493.9 | 95.5 | 64.9 | 76.77 | 1980 | 2619 | 71 | 0.0 | 1.2 |
| native-1 | timed | 122474 | 501.2 | 96.9 | 67.1 | 79.04 | 1980 | 2619 | 73 | 0.0 | 0.8 |
| turbo-1 | warmup | 46919 | 468.2 | 89.1 | 50.9 | 48.02 | 1980 | 2619 | 72 | 0.0 | 3.5 |
| turbo-1 | timed | 44878 | 485.6 | 91.3 | 53.3 | 56.28 | 1980 | 2619 | 73 | 0.0 | 1.4 |
| candidate-1 | warmup | 43359 | 463.5 | 88.3 | 51.5 | 47.61 | 1980 | 2619 | 74 | 0.0 | 5.0 |
| candidate-1 | timed | 41542 | 481.9 | 90.6 | 53.8 | 56.28 | 1980 | 2619 | 74 | 0.0 | 1.6 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 122474 | 96.9 | 7.7 | 150.7 | 0.05 | 0.18 |
| turbo-1 | 0 | 44878 | 91.3 | 9.6 | 153.8 | 0.21 | 0.21 |
| candidate-1 | 0 | 41542 | 90.6 | 9.9 | 154.0 | 0.13 | 0.21 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -66.08% | +194.82% |
| Hybrid attention | -7.43% | +8.03% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

turbo-1 · timed thermal slowdown ranks none · software power cap ranks 4.

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 3.
