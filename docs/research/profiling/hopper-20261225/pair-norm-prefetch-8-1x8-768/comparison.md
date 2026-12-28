# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +172.78% | -9.442 | +0.00143 |
| Hybrid attention | +3.22% | +0.000 | +0.00135 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5774 | 1.0000× | 147.3 | 69.12 | 0 | 1.002 |
| Hybrid attention | 1 | 11.5708 | 2.6426× | 389.4 | 59.68 | 0.052788 | 1.031 |
| pair-norm | 1 | 11.2094 | 2.7278× | 401.9 | 59.68 | 0.096088 | 1.048 |

## Candidate evidence

Candidate pair-norm · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/latent/base_blocks.py`

First-batch calls to openfold3.core.model.latent.base_blocks:_PairLayerNorm._fused on rank zero by round were [492].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid attention | 1 | 360 / 0 | 360 / 16 |
| pair-norm | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94672 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid attention | 0.94621 | -0.00051 | single target |
| dockq_protein_protein_w | 1 | pair-norm | 0.94668 | -0.00004 | single target |
| gdt_ts | 4 | Native | 0.91458 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid attention | 0.91640 | +0.00182 | +0.00029, +0.00432 |
| gdt_ts | 4 | pair-norm | 0.91484 | +0.00026 | -0.00354, +0.00369 |
| lddt_inter_protein_ligand | 1 | Native | 0.85684 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid attention | 0.86936 | +0.01251 | single target |
| lddt_inter_protein_ligand | 1 | pair-norm | 0.86058 | +0.00373 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94722 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid attention | 0.94580 | -0.00142 | single target |
| lddt_inter_protein_protein | 1 | pair-norm | 0.95437 | +0.00715 | single target |
| lddt_intra_complex | 3 | Native | 0.94440 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid attention | 0.94409 | -0.00031 | -0.00053, -0.00017 |
| lddt_intra_complex | 3 | pair-norm | 0.94464 | +0.00024 | -0.00040, +0.00073 |
| lddt_intra_dna | 1 | Native | 0.76714 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid attention | 0.76715 | +0.00001 | single target |
| lddt_intra_dna | 1 | pair-norm | 0.77036 | +0.00322 | single target |
| lddt_intra_protein | 1 | Native | 0.98146 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid attention | 0.98124 | -0.00022 | single target |
| lddt_intra_protein | 1 | pair-norm | 0.98140 | -0.00005 | single target |
| lddt_intra_rna | 1 | Native | 0.95749 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid attention | 0.95692 | -0.00057 | single target |
| lddt_intra_rna | 1 | pair-norm | 0.95719 | -0.00030 | single target |
| rasa | 1 | Native | 0.54736 | +0.00000 | single target |
| rasa | 1 | Hybrid attention | 0.53961 | -0.00775 | single target |
| rasa | 1 | pair-norm | 0.54003 | -0.00732 | single target |
| rmsd | 4 | Native | 1.01589 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid attention | 1.00375 | -0.01214 | -0.03261, -0.00038 |
| rmsd | 4 | pair-norm | 1.01514 | -0.00075 | -0.02072, +0.02515 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 128941 | 499.0 | 96.2 | 65.2 | 76.83 | 1980 | 2619 | 73 | 0.0 | 2.2 |
| native-1 | timed | 123408 | 504.2 | 96.7 | 66.8 | 79.04 | 1980 | 2619 | 73 | 0.0 | 0.6 |
| turbo-1 | warmup | 47267 | 473.3 | 89.3 | 50.9 | 48.01 | 1980 | 2619 | 75 | 0.1 | 5.8 |
| turbo-1 | timed | 45234 | 488.2 | 91.2 | 53.0 | 56.27 | 1980 | 2619 | 76 | 0.0 | 1.6 |
| candidate-1 | warmup | 45658 | 468.6 | 88.5 | 51.5 | 47.66 | 1980 | 2619 | 74 | 0.1 | 3.8 |
| candidate-1 | timed | 43682 | 487.7 | 90.6 | 54.9 | 56.30 | 1980 | 2619 | 75 | 0.0 | 0.9 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 123408 | 96.7 | 7.7 | 150.7 | 0.05 | 0.20 |
| turbo-1 | 0 | 45234 | 91.2 | 9.6 | 154.2 | 0.12 | 0.21 |
| candidate-1 | 0 | 43682 | 90.6 | 9.8 | 153.9 | 0.01 | 0.15 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -64.60% | +182.52% |
| Hybrid attention | -3.43% | +3.55% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

turbo-1 · timed thermal slowdown ranks none · software power cap ranks 0, 4.

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 0, 4.
