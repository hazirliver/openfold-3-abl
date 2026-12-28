# OpenFold3 · 384 tokens · 1×8 H100 · 3 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +40.43% | +0.018 | -0.00069 |
| cuEq | +7.57% | +0.000 | +0.00008 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8149 | 1.0000× | 402.9 | 24.18 | 0 | 1.087 |
| Native | 2 | 6.8388 | 1.0000× | 401.5 | 24.18 | 0 | 1.126 |
| Native | 3 | 6.8486 | 1.0000× | 401.0 | 24.18 | 0 | 1.154 |
| cuEq | 1 | 5.2201 | 1.3055× | 526.0 | 24.20 | 0.060643 | 1.192 |
| cuEq | 2 | 5.1693 | 1.3230× | 531.2 | 24.20 | 0.033114 | 1.33 |
| cuEq | 3 | 5.2492 | 1.3047× | 523.1 | 24.20 | 0.025076 | 1.123 |
| msa-readinto | 1 | 4.8529 | 1.4043× | 565.8 | 24.20 | 0.032489 | 1.09 |
| msa-readinto | 2 | 4.8779 | 1.4020× | 562.9 | 24.20 | 0.067102 | 1.106 |
| msa-readinto | 3 | 4.8605 | 1.4090× | 565.0 | 24.20 | 0.083943 | 1.102 |

## Candidate evidence

Candidate msa-readinto · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/data/io/sequence/msa.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Native | 2 | 0 / 0 | 0 / 0 |
| Native | 3 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| cuEq | 2 | 0 / 0 | 0 / 0 |
| cuEq | 3 | 0 / 0 | 0 / 0 |
| msa-readinto | 1 | 0 / 0 | 0 / 0 |
| msa-readinto | 2 | 0 / 0 | 0 / 0 |
| msa-readinto | 3 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94603 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94444 | -0.00159 | single target |
| dockq_protein_protein_w | 1 | msa-readinto | 0.94592 | -0.00010 | single target |
| gdt_ts | 4 | Native | 0.91317 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91431 | +0.00114 | +0.00002, +0.00288 |
| gdt_ts | 4 | msa-readinto | 0.91282 | -0.00035 | -0.00155, +0.00068 |
| lddt_inter_protein_ligand | 1 | Native | 0.86192 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86401 | +0.00209 | single target |
| lddt_inter_protein_ligand | 1 | msa-readinto | 0.86522 | +0.00329 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95100 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94703 | -0.00397 | single target |
| lddt_inter_protein_protein | 1 | msa-readinto | 0.94923 | -0.00176 | single target |
| lddt_intra_complex | 3 | Native | 0.94449 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94509 | +0.00059 | +0.00025, +0.00121 |
| lddt_intra_complex | 3 | msa-readinto | 0.94443 | -0.00006 | -0.00066, +0.00055 |
| lddt_intra_dna | 1 | Native | 0.76459 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76612 | +0.00153 | single target |
| lddt_intra_dna | 1 | msa-readinto | 0.76524 | +0.00064 | single target |
| lddt_intra_protein | 1 | Native | 0.98312 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98345 | +0.00033 | single target |
| lddt_intra_protein | 1 | msa-readinto | 0.98252 | -0.00060 | single target |
| lddt_intra_rna | 1 | Native | 0.95645 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95709 | +0.00065 | single target |
| lddt_intra_rna | 1 | msa-readinto | 0.95612 | -0.00032 | single target |
| rasa | 1 | Native | 0.54414 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54151 | -0.00262 | single target |
| rasa | 1 | msa-readinto | 0.54028 | -0.00386 | single target |
| rmsd | 4 | Native | 1.02601 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02028 | -0.00573 | -0.02133, +0.00356 |
| rmsd | 4 | msa-readinto | 1.02483 | -0.00118 | -0.01625, +0.00825 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24140 | 415.4 | 87.1 | 48.5 | 24.29 | 1980 | 2619 | 70 | 0.0 | 5.9 |
| native-1 | timed | 22842 | 421.5 | 83.6 | 45.6 | 26.31 | 1980 | 2619 | 71 | 0.0 | 4.0 |
| native-2 | warmup | 24081 | 411.8 | 81.4 | 41.8 | 24.23 | 1980 | 2619 | 70 | 0.0 | 2.4 |
| native-2 | timed | 22866 | 417.9 | 83.6 | 46.7 | 26.31 | 1980 | 2619 | 71 | 0.0 | 4.0 |
| native-3 | warmup | 24149 | 411.6 | 85.7 | 50.2 | 24.27 | 1980 | 2619 | 69 | 0.0 | 10.2 |
| native-3 | timed | 22887 | 420.0 | 84.1 | 46.1 | 26.31 | 1980 | 2619 | 71 | 0.0 | 4.0 |
| cueq-1 | warmup | 14778 | 310.8 | 64.7 | 30.0 | 22.20 | 1980 | 2619 | 68 | 0.0 | 9.7 |
| cueq-1 | timed | 13950 | 336.1 | 73.6 | 30.0 | 26.14 | 1980 | 2619 | 71 | 0.0 | 7.0 |
| cueq-2 | warmup | 14786 | 308.6 | 65.5 | 27.2 | 22.19 | 1980 | 2619 | 69 | 0.0 | 9.7 |
| cueq-2 | timed | 13894 | 335.1 | 73.9 | 30.7 | 26.14 | 1980 | 2619 | 69 | 0.0 | 6.3 |
| cueq-3 | warmup | 14775 | 311.5 | 61.2 | 25.6 | 22.26 | 1980 | 2619 | 68 | 0.0 | 8.5 |
| cueq-3 | timed | 13970 | 332.0 | 73.9 | 30.4 | 26.14 | 1980 | 2619 | 69 | 0.0 | 5.3 |
| candidate-1 | warmup | 14689 | 319.3 | 62.4 | 26.7 | 22.31 | 1980 | 2619 | 68 | 0.0 | 10.1 |
| candidate-1 | timed | 13559 | 349.0 | 73.5 | 32.7 | 26.14 | 1980 | 2619 | 69 | 0.0 | 3.3 |
| candidate-2 | warmup | 14725 | 311.1 | 61.3 | 25.9 | 22.31 | 1980 | 2619 | 69 | 0.0 | 10.5 |
| candidate-2 | timed | 13585 | 348.2 | 73.7 | 33.6 | 26.14 | 1980 | 2619 | 70 | 0.0 | 2.8 |
| candidate-3 | warmup | 14703 | 312.6 | 61.5 | 28.4 | 22.35 | 1980 | 2619 | 68 | 0.0 | 4.9 |
| candidate-3 | timed | 13559 | 350.7 | 72.8 | 32.0 | 26.14 | 1980 | 2619 | 69 | 0.0 | 1.7 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22842 | 83.6 | 10.3 | 151.0 | 0.20 | 0.24 |
| native-2 | 0 | 22866 | 83.6 | 10.4 | 150.4 | 0.01 | 0.14 |
| native-3 | 0 | 22887 | 84.1 | 10.4 | 150.3 | 0.01 | 0.14 |
| cueq-1 | 0 | 13950 | 73.6 | 11.5 | 151.8 | 0.01 | 0.14 |
| cueq-2 | 0 | 13894 | 73.9 | 11.6 | 151.9 | 0.26 | 0.27 |
| cueq-3 | 0 | 13970 | 73.9 | 11.5 | 151.9 | 0.26 | 0.27 |
| candidate-1 | 0 | 13559 | 73.5 | 11.5 | 149.0 | 0.01 | 0.14 |
| candidate-2 | 0 | 13585 | 73.7 | 11.5 | 149.1 | 0.01 | 0.14 |
| candidate-3 | 0 | 13559 | 72.8 | 11.5 | 149.8 | 0.01 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -40.64% | +68.46% |
| cuEq | -2.80% | +2.88% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

cueq-1 · timed thermal slowdown ranks none · software power cap ranks 7.

candidate-2 · timed thermal slowdown ranks none · software power cap ranks 7.
