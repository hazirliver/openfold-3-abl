# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +54.28% | +0.018 | +0.00368 |
| cuEq | +38.72% | +0.000 | +0.00178 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.9796 | 1.0000× | 344.1 | 24.18 | 0 | 1.134 |
| cuEq | 1 | 7.1751 | 1.1121× | 382.7 | 24.20 | 0.029488 | 1.133 |
| prefetch-8 | 1 | 5.1723 | 1.5428× | 530.9 | 24.20 | 0.027906 | 1.088 |

## Candidate evidence

Candidate prefetch-8 · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/data/framework/data_module.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| prefetch-8 | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95081 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95070 | -0.00011 | single target |
| dockq_protein_protein_w | 1 | prefetch-8 | 0.95062 | -0.00019 | single target |
| gdt_ts | 4 | Native | 0.91286 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.90738 | -0.00548 | -0.01312, -0.00055 |
| gdt_ts | 4 | prefetch-8 | 0.91315 | +0.00030 | -0.00087, +0.00137 |
| lddt_inter_protein_ligand | 1 | Native | 0.85274 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.84765 | -0.00509 | single target |
| lddt_inter_protein_ligand | 1 | prefetch-8 | 0.86777 | +0.01503 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94748 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95276 | +0.00528 | single target |
| lddt_inter_protein_protein | 1 | prefetch-8 | 0.95399 | +0.00651 | single target |
| lddt_intra_complex | 3 | Native | 0.94234 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94377 | +0.00143 | -0.00015, +0.00418 |
| lddt_intra_complex | 3 | prefetch-8 | 0.94351 | +0.00117 | -0.00036, +0.00378 |
| lddt_intra_dna | 1 | Native | 0.76962 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.77190 | +0.00228 | single target |
| lddt_intra_dna | 1 | prefetch-8 | 0.76900 | -0.00062 | single target |
| lddt_intra_protein | 1 | Native | 0.98237 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98653 | +0.00416 | single target |
| lddt_intra_protein | 1 | prefetch-8 | 0.98624 | +0.00387 | single target |
| lddt_intra_rna | 1 | Native | 0.95150 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95197 | +0.00047 | single target |
| lddt_intra_rna | 1 | prefetch-8 | 0.95144 | -0.00006 | single target |
| rasa | 1 | Native | 0.55527 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55503 | -0.00024 | single target |
| rasa | 1 | prefetch-8 | 0.54928 | -0.00599 | single target |
| rmsd | 4 | Native | 1.03295 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.05609 | +0.02313 | -0.00086, +0.06223 |
| rmsd | 4 | prefetch-8 | 1.03163 | -0.00133 | -0.00712, +0.00516 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24594 | 384.3 | 81.8 | 37.4 | 24.28 | 1980 | 2619 | 69 | 0.0 | 4.7 |
| native-1 | timed | 24047 | 378.4 | 85.4 | 39.9 | 26.30 | 1980 | 2619 | 71 | 0.0 | 4.0 |
| cueq-1 | warmup | 16372 | 273.7 | 69.9 | 21.4 | 22.57 | 1980 | 2619 | 67 | 0.0 | 10.9 |
| cueq-1 | timed | 15963 | 275.8 | 78.0 | 22.3 | 26.13 | 1980 | 2619 | 69 | 0.0 | 8.3 |
| candidate-1 | warmup | 14733 | 313.2 | 63.8 | 28.3 | 22.19 | 1980 | 2619 | 68 | 0.0 | 6.9 |
| candidate-1 | timed | 13879 | 333.9 | 74.3 | 30.7 | 26.14 | 1980 | 2619 | 69 | 0.0 | 6.5 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 24047 | 85.4 | 9.8 | 147.4 | 0.18 | 0.23 |
| cueq-1 | 0 | 15963 | 78.0 | 9.9 | 148.5 | 0.01 | 0.14 |
| candidate-1 | 0 | 13879 | 74.3 | 11.6 | 151.8 | 0.01 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -42.28% | +73.26% |
| cuEq | -13.06% | +15.02% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
