# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +164.41% | -9.442 | +0.00069 |
| cuEq | +10.99% | -0.066 | +0.00121 |
| TPF both | +7.12% | -9.442 | +0.00075 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5485 | 1.0000× | 147.5 | 69.12 | 0 | 1.076 |
| cuEq | 1 | 12.8238 | 2.3822× | 351.3 | 59.74 | 0.02707 | 0.9975 |
| TPF both | 1 | 12.3767 | 2.4682× | 364.0 | 69.12 | 0.036554 | 1.03 |
| hybrid-attn | 1 | 11.5536 | 2.6441× | 389.9 | 59.68 | 0.026166 | 0.991 |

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
| dockq_protein_protein_w | 1 | Native | 0.94664 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94655 | -0.00009 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94606 | -0.00059 | single target |
| dockq_protein_protein_w | 1 | hybrid-attn | 0.94514 | -0.00150 | single target |
| gdt_ts | 4 | Native | 0.91685 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91623 | -0.00062 | -0.00344, +0.00198 |
| gdt_ts | 4 | TPF both | 0.91670 | -0.00015 | -0.00356, +0.00311 |
| gdt_ts | 4 | hybrid-attn | 0.91571 | -0.00114 | -0.00475, +0.00124 |
| lddt_inter_protein_ligand | 1 | Native | 0.86544 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86362 | -0.00182 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86774 | +0.00230 | single target |
| lddt_inter_protein_ligand | 1 | hybrid-attn | 0.86640 | +0.00096 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94800 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94628 | -0.00172 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94564 | -0.00236 | single target |
| lddt_inter_protein_protein | 1 | hybrid-attn | 0.94776 | -0.00024 | single target |
| lddt_intra_complex | 3 | Native | 0.94523 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94420 | -0.00104 | -0.00232, -0.00006 |
| lddt_intra_complex | 3 | TPF both | 0.94497 | -0.00026 | -0.00047, -0.00008 |
| lddt_intra_complex | 3 | hybrid-attn | 0.94529 | +0.00006 | -0.00040, +0.00087 |
| lddt_intra_dna | 1 | Native | 0.76848 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76779 | -0.00070 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76666 | -0.00182 | single target |
| lddt_intra_dna | 1 | hybrid-attn | 0.76748 | -0.00100 | single target |
| lddt_intra_protein | 1 | Native | 0.98334 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98085 | -0.00249 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98299 | -0.00034 | single target |
| lddt_intra_protein | 1 | hybrid-attn | 0.98406 | +0.00072 | single target |
| lddt_intra_rna | 1 | Native | 0.95761 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95754 | -0.00007 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95768 | +0.00008 | single target |
| lddt_intra_rna | 1 | hybrid-attn | 0.95741 | -0.00019 | single target |
| rasa | 1 | Native | 0.53779 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54429 | +0.00650 | single target |
| rasa | 1 | TPF both | 0.54106 | +0.00327 | single target |
| rasa | 1 | hybrid-attn | 0.54211 | +0.00432 | single target |
| rmsd | 4 | Native | 0.99865 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.00900 | +0.01036 | +0.00161, +0.01911 |
| rmsd | 4 | TPF both | 0.99852 | -0.00013 | -0.01594, +0.01336 |
| rmsd | 4 | hybrid-attn | 1.00660 | +0.00795 | +0.00258, +0.01762 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 123751 | 478.7 | 96.4 | 66.2 | 76.83 | 1980 | 2619 | 65 | 0.0 | 1.6 |
| native-1 | timed | 118134 | 483.8 | 97.0 | 67.1 | 79.04 | 1980 | 2619 | 60 | 0.0 | 0.5 |
| cueq-1 | warmup | 50723 | 450.2 | 86.9 | 45.2 | 45.75 | 1980 | 2619 | 69 | 0.0 | 5.3 |
| cueq-1 | timed | 47921 | 467.7 | 92.2 | 48.6 | 56.32 | 1980 | 2619 | 63 | 0.0 | 2.0 |
| turbo-1 | warmup | 49235 | 455.8 | 89.1 | 54.5 | 74.52 | 1980 | 2619 | 68 | 0.0 | 3.9 |
| turbo-1 | timed | 46943 | 475.3 | 92.2 | 58.1 | 78.91 | 1980 | 2619 | 69 | 0.0 | 0.8 |
| candidate-1 | warmup | 45556 | 455.3 | 89.4 | 51.0 | 48.01 | 1980 | 2619 | 68 | 0.0 | 2.0 |
| candidate-1 | timed | 43307 | 467.0 | 90.8 | 53.1 | 56.28 | 1980 | 2619 | 65 | 0.0 | 1.3 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 118134 | 97.0 | 7.7 | 150.9 | 0.05 | 0.18 |
| cueq-1 | 0 | 47921 | 92.2 | 9.3 | 153.5 | 0.11 | 0.19 |
| turbo-1 | 0 | 46943 | 92.2 | 9.4 | 153.9 | 0.11 | 0.20 |
| candidate-1 | 0 | 43307 | 90.8 | 9.6 | 154.4 | 0.01 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -63.34% | +172.78% |
| cuEq | -9.63% | +10.65% |
| TPF both | -7.74% | +8.39% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
