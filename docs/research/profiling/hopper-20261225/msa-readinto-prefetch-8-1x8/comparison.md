# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +40.32% | +0.018 | -0.00041 |
| cuEq | +5.90% | +0.000 | +0.00011 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8232 | 1.0000× | 402.5 | 24.18 | 0 | 1.091 |
| cuEq | 1 | 5.1493 | 1.3251× | 533.3 | 24.20 | 0.070092 | 1.104 |
| msa-readinto | 1 | 4.8625 | 1.4032× | 564.7 | 24.20 | 0.055743 | 1.124 |

## Candidate evidence

Candidate msa-readinto · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/data/io/sequence/msa.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| msa-readinto | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94618 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94423 | -0.00194 | single target |
| dockq_protein_protein_w | 1 | msa-readinto | 0.94583 | -0.00035 | single target |
| gdt_ts | 4 | Native | 0.91536 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91251 | -0.00286 | -0.00905, +0.00138 |
| gdt_ts | 4 | msa-readinto | 0.91504 | -0.00033 | -0.00225, +0.00163 |
| lddt_inter_protein_ligand | 1 | Native | 0.87455 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.85933 | -0.01522 | single target |
| lddt_inter_protein_ligand | 1 | msa-readinto | 0.87200 | -0.00255 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94892 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95103 | +0.00211 | single target |
| lddt_inter_protein_protein | 1 | msa-readinto | 0.94809 | -0.00084 | single target |
| lddt_intra_complex | 3 | Native | 0.94496 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94551 | +0.00055 | +0.00022, +0.00117 |
| lddt_intra_complex | 3 | msa-readinto | 0.94505 | +0.00009 | -0.00013, +0.00041 |
| lddt_intra_dna | 1 | Native | 0.76582 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76669 | +0.00087 | single target |
| lddt_intra_dna | 1 | msa-readinto | 0.76623 | +0.00041 | single target |
| lddt_intra_protein | 1 | Native | 0.98422 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98449 | +0.00027 | single target |
| lddt_intra_protein | 1 | msa-readinto | 0.98413 | -0.00009 | single target |
| lddt_intra_rna | 1 | Native | 0.95782 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95619 | -0.00162 | single target |
| lddt_intra_rna | 1 | msa-readinto | 0.95667 | -0.00115 | single target |
| rasa | 1 | Native | 0.53543 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54401 | +0.00858 | single target |
| rasa | 1 | msa-readinto | 0.53824 | +0.00281 | single target |
| rmsd | 4 | Native | 1.01627 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02957 | +0.01330 | -0.01727, +0.05971 |
| rmsd | 4 | msa-readinto | 1.01322 | -0.00305 | -0.01710, +0.00879 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24042 | 396.4 | 79.9 | 40.6 | 24.26 | 1980 | 2619 | 69 | 0.0 | 5.0 |
| native-1 | timed | 22864 | 411.5 | 81.8 | 45.5 | 26.31 | 1980 | 2619 | 72 | 0.0 | 3.5 |
| cueq-1 | warmup | 14697 | 316.5 | 62.2 | 27.3 | 22.19 | 1980 | 2619 | 68 | 0.0 | 5.4 |
| cueq-1 | timed | 13812 | 334.1 | 74.4 | 30.4 | 26.14 | 1980 | 2619 | 71 | 0.0 | 6.6 |
| candidate-1 | warmup | 14725 | 312.9 | 60.0 | 25.0 | 22.30 | 1980 | 2619 | 68 | 0.0 | 4.2 |
| candidate-1 | timed | 13560 | 350.2 | 74.8 | 33.3 | 26.14 | 1980 | 2619 | 70 | 0.0 | 4.0 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22864 | 81.8 | 10.4 | 150.3 | 0.00 | 0.14 |
| cueq-1 | 0 | 13812 | 74.4 | 11.5 | 151.5 | 0.25 | 0.27 |
| candidate-1 | 0 | 13560 | 74.8 | 11.5 | 149.6 | 0.01 | 0.15 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -40.69% | +68.61% |
| cuEq | -1.82% | +1.86% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
