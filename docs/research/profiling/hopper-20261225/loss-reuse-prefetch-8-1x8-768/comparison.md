# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +141.57% | -9.762 | +0.00027 |
| cuEq | +1.56% | -0.386 | +0.00121 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5252 | 1.0000× | 147.6 | 69.12 | 0 | 1.003 |
| cuEq | 1 | 12.8334 | 2.3786× | 351.0 | 59.74 | 0.02524 | 1.017 |
| loss-reuse | 1 | 12.6362 | 2.4157× | 356.5 | 59.36 | 0.025667 | 1.018 |

## Candidate evidence

Candidate loss-reuse · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/loss/diffusion.py`

First-batch calls to openfold3.core.loss.diffusion:_prepare_lddt_reuse on rank zero by round were [1].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| loss-reuse | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95057 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95058 | +0.00001 | single target |
| dockq_protein_protein_w | 1 | loss-reuse | 0.95099 | +0.00042 | single target |
| gdt_ts | 4 | Native | 0.91320 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.90828 | -0.00492 | -0.01601, +0.00126 |
| gdt_ts | 4 | loss-reuse | 0.90869 | -0.00450 | -0.01640, +0.00288 |
| lddt_inter_protein_ligand | 1 | Native | 0.83573 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.83369 | -0.00204 | single target |
| lddt_inter_protein_ligand | 1 | loss-reuse | 0.84568 | +0.00994 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94774 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94403 | -0.00372 | single target |
| lddt_inter_protein_protein | 1 | loss-reuse | 0.94879 | +0.00105 | single target |
| lddt_intra_complex | 3 | Native | 0.94220 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94251 | +0.00031 | -0.00041, +0.00160 |
| lddt_intra_complex | 3 | loss-reuse | 0.94179 | -0.00041 | -0.00066, -0.00017 |
| lddt_intra_dna | 1 | Native | 0.77031 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.77242 | +0.00211 | single target |
| lddt_intra_dna | 1 | loss-reuse | 0.77226 | +0.00194 | single target |
| lddt_intra_protein | 1 | Native | 0.98013 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98198 | +0.00185 | single target |
| lddt_intra_protein | 1 | loss-reuse | 0.97995 | -0.00018 | single target |
| lddt_intra_rna | 1 | Native | 0.95301 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95271 | -0.00029 | single target |
| lddt_intra_rna | 1 | loss-reuse | 0.95200 | -0.00101 | single target |
| rasa | 1 | Native | 0.56189 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55978 | -0.00211 | single target |
| rasa | 1 | loss-reuse | 0.55323 | -0.00866 | single target |
| rmsd | 4 | Native | 1.03078 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.04843 | +0.01764 | -0.00650, +0.05928 |
| rmsd | 4 | loss-reuse | 1.05333 | +0.02254 | -0.00112, +0.06389 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 125260 | 486.4 | 96.4 | 65.8 | 76.86 | 1980 | 2619 | 62 | 0.0 | 1.5 |
| native-1 | timed | 120202 | 492.3 | 96.9 | 66.8 | 79.04 | 1980 | 2619 | 62 | 0.0 | 0.2 |
| cueq-1 | warmup | 50921 | 449.9 | 87.0 | 45.4 | 45.79 | 1980 | 2619 | 62 | 0.0 | 4.5 |
| cueq-1 | timed | 48704 | 474.4 | 92.2 | 48.2 | 56.32 | 1980 | 2619 | 63 | 0.0 | 1.4 |
| candidate-1 | warmup | 50456 | 452.7 | 87.1 | 45.4 | 45.61 | 1980 | 2619 | 61 | 0.0 | 3.8 |
| candidate-1 | timed | 48287 | 479.0 | 92.8 | 48.9 | 56.31 | 1980 | 2619 | 64 | 0.0 | 1.7 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 120202 | 96.9 | 7.7 | 151.2 | 0.00 | 0.17 |
| cueq-1 | 0 | 48704 | 92.2 | 9.3 | 153.6 | 0.01 | 0.15 |
| candidate-1 | 0 | 48287 | 92.8 | 9.3 | 153.7 | 0.00 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -59.83% | +148.93% |
| cuEq | -0.86% | +0.86% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
