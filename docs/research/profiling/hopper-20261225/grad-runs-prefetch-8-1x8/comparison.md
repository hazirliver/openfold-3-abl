# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +34.69% | +0.018 | -0.00013 |
| cuEq | +2.44% | +0.000 | +0.00292 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.7797 | 1.0000× | 405.0 | 24.18 | 0 | 1.227 |
| cuEq | 1 | 5.1565 | 1.3148× | 532.5 | 24.20 | 0.041163 | 1.102 |
| grad-runs | 1 | 5.0336 | 1.3469× | 545.5 | 24.20 | 0.027929 | 1.145 |

## Candidate evidence

Candidate grad-runs · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/utils/grad_manager.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| grad-runs | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95085 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95062 | -0.00023 | single target |
| dockq_protein_protein_w | 1 | grad-runs | 0.95076 | -0.00008 | single target |
| gdt_ts | 4 | Native | 0.91201 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.90934 | -0.00267 | -0.00802, +0.00060 |
| gdt_ts | 4 | grad-runs | 0.91220 | +0.00020 | -0.00193, +0.00252 |
| lddt_inter_protein_ligand | 1 | Native | 0.83545 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.83650 | +0.00106 | single target |
| lddt_inter_protein_ligand | 1 | grad-runs | 0.83485 | -0.00060 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95256 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94671 | -0.00585 | single target |
| lddt_inter_protein_protein | 1 | grad-runs | 0.95341 | +0.00085 | single target |
| lddt_intra_complex | 3 | Native | 0.94379 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94233 | -0.00146 | -0.00397, +0.00054 |
| lddt_intra_complex | 3 | grad-runs | 0.94372 | -0.00007 | -0.00043, +0.00027 |
| lddt_intra_dna | 1 | Native | 0.76951 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76898 | -0.00053 | single target |
| lddt_intra_dna | 1 | grad-runs | 0.76946 | -0.00005 | single target |
| lddt_intra_protein | 1 | Native | 0.98635 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98223 | -0.00412 | single target |
| lddt_intra_protein | 1 | grad-runs | 0.98666 | +0.00031 | single target |
| lddt_intra_rna | 1 | Native | 0.95216 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95064 | -0.00153 | single target |
| lddt_intra_rna | 1 | grad-runs | 0.95145 | -0.00071 | single target |
| rasa | 1 | Native | 0.56190 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55904 | -0.00287 | single target |
| rasa | 1 | grad-runs | 0.56031 | -0.00159 | single target |
| rmsd | 4 | Native | 1.03357 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.04045 | +0.00688 | +0.00261, +0.01158 |
| rmsd | 4 | grad-runs | 1.03290 | -0.00067 | -0.00528, +0.00495 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23659 | 394.2 | 80.1 | 38.7 | 24.24 | 1980 | 2619 | 66 | 0.0 | 6.7 |
| native-1 | timed | 22488 | 412.5 | 82.8 | 45.5 | 26.31 | 1980 | 2619 | 67 | 0.0 | 3.0 |
| cueq-1 | warmup | 14438 | 307.4 | 62.9 | 27.9 | 22.25 | 1980 | 2619 | 63 | 0.0 | 8.2 |
| cueq-1 | timed | 13642 | 333.9 | 73.7 | 29.8 | 26.14 | 1980 | 2619 | 65 | 0.0 | 5.7 |
| candidate-1 | warmup | 14224 | 312.6 | 62.5 | 27.6 | 22.15 | 1980 | 2619 | 65 | 0.0 | 8.7 |
| candidate-1 | timed | 13525 | 338.4 | 75.9 | 32.0 | 26.14 | 1980 | 2619 | 65 | 0.0 | 5.6 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22488 | 82.8 | 10.3 | 151.5 | 0.02 | 0.14 |
| cueq-1 | 0 | 13642 | 73.7 | 11.5 | 152.7 | 0.26 | 0.28 |
| candidate-1 | 0 | 13525 | 75.9 | 11.6 | 152.7 | 0.00 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -39.86% | +66.28% |
| cuEq | -0.86% | +0.87% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
