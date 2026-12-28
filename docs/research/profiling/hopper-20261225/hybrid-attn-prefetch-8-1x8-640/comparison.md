# OpenFold3 · 640 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +129.86% | -4.129 | -0.00016 |
| cuEq | +8.97% | -0.046 | -0.00003 |
| TPF both | +5.56% | -4.129 | -0.00028 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 19.5486 | 1.0000× | 204.6 | 47.23 | 0 | 1.014 |
| cuEq | 1 | 9.2674 | 2.1094× | 431.5 | 43.15 | 0.031003 | 1.016 |
| TPF both | 1 | 8.9770 | 2.1776× | 445.5 | 47.23 | 0.038096 | 1.077 |
| hybrid-attn | 1 | 8.5046 | 2.2986× | 470.3 | 43.10 | 0.027258 | 1.022 |

## Candidate evidence

Candidate hybrid-attn · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/heads/prediction_heads.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| TPF both | 1 | 360 / 16 | 360 / 16 |
| hybrid-attn | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94547 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94794 | +0.00247 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.91550 | -0.02997 | single target |
| dockq_protein_protein_w | 1 | hybrid-attn | 0.94793 | +0.00245 | single target |
| gdt_ts | 4 | Native | 0.91398 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91377 | -0.00020 | -0.00103, +0.00083 |
| gdt_ts | 4 | TPF both | 0.91434 | +0.00036 | -0.00014, +0.00109 |
| gdt_ts | 4 | hybrid-attn | 0.91324 | -0.00074 | -0.00108, -0.00045 |
| lddt_inter_protein_ligand | 1 | Native | 0.85642 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.85857 | +0.00216 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86060 | +0.00418 | single target |
| lddt_inter_protein_ligand | 1 | hybrid-attn | 0.86472 | +0.00830 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94867 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95012 | +0.00146 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94845 | -0.00021 | single target |
| lddt_inter_protein_protein | 1 | hybrid-attn | 0.94833 | -0.00034 | single target |
| lddt_intra_complex | 3 | Native | 0.94491 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94378 | -0.00113 | -0.00311, -0.00000 |
| lddt_intra_complex | 3 | TPF both | 0.94459 | -0.00032 | -0.00103, +0.00029 |
| lddt_intra_complex | 3 | hybrid-attn | 0.94410 | -0.00081 | -0.00210, -0.00016 |
| lddt_intra_dna | 1 | Native | 0.76722 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76451 | -0.00271 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76586 | -0.00136 | single target |
| lddt_intra_dna | 1 | hybrid-attn | 0.76406 | -0.00316 | single target |
| lddt_intra_protein | 1 | Native | 0.98334 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.97993 | -0.00342 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98234 | -0.00101 | single target |
| lddt_intra_protein | 1 | hybrid-attn | 0.98121 | -0.00213 | single target |
| lddt_intra_rna | 1 | Native | 0.95729 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95724 | -0.00005 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95673 | -0.00056 | single target |
| lddt_intra_rna | 1 | hybrid-attn | 0.95699 | -0.00031 | single target |
| rasa | 1 | Native | 0.54215 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54402 | +0.00187 | single target |
| rasa | 1 | TPF both | 0.54281 | +0.00066 | single target |
| rasa | 1 | hybrid-attn | 0.53924 | -0.00291 | single target |
| rmsd | 4 | Native | 1.02060 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02182 | +0.00121 | -0.00347, +0.00505 |
| rmsd | 4 | TPF both | 1.02116 | +0.00056 | -0.00529, +0.00422 |
| rmsd | 4 | hybrid-attn | 1.02489 | +0.00429 | +0.00279, +0.00579 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 80126 | 482.6 | 93.2 | 61.8 | 53.44 | 1980 | 2619 | 71 | 0.0 | 2.1 |
| native-1 | timed | 76697 | 490.4 | 94.8 | 64.0 | 55.67 | 1980 | 2619 | 72 | 0.0 | 0.7 |
| cueq-1 | warmup | 35492 | 420.7 | 80.4 | 41.2 | 36.33 | 1980 | 2619 | 69 | 0.0 | 5.3 |
| cueq-1 | timed | 33541 | 455.3 | 89.1 | 46.4 | 43.70 | 1980 | 2619 | 73 | 0.0 | 2.2 |
| turbo-1 | warmup | 34302 | 441.1 | 87.2 | 50.6 | 53.21 | 1980 | 2619 | 71 | 0.0 | 6.8 |
| turbo-1 | timed | 32738 | 460.4 | 89.4 | 53.6 | 56.75 | 1980 | 2619 | 72 | 0.0 | 1.7 |
| candidate-1 | warmup | 32232 | 422.0 | 82.4 | 44.8 | 37.79 | 1980 | 2619 | 70 | 0.0 | 10.6 |
| candidate-1 | timed | 30546 | 450.9 | 87.3 | 49.6 | 43.71 | 1980 | 2619 | 71 | 0.0 | 1.7 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 76697 | 94.8 | 8.2 | 149.9 | 0.07 | 0.18 |
| cueq-1 | 0 | 33541 | 89.1 | 10.0 | 152.8 | 0.01 | 0.15 |
| turbo-1 | 0 | 32738 | 89.4 | 10.1 | 153.5 | 0.00 | 0.15 |
| candidate-1 | 0 | 30546 | 87.3 | 10.4 | 153.3 | 0.17 | 0.22 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -60.17% | +151.09% |
| cuEq | -8.93% | +9.80% |
| TPF both | -6.69% | +7.17% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

native-1 · timed thermal slowdown ranks none · software power cap ranks 3.
