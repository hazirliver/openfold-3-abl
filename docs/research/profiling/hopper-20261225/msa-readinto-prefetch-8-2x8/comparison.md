# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +39.55% | +0.018 | -0.00305 |
| cuEq | +5.01% | +0.000 | -0.00123 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.9077 | 1.0000× | 795.6 | 25.08 | 0 | 1.033 |
| cuEq | 1 | 5.1979 | 1.3289× | 1057.3 | 25.10 | 0.027592 | 1.193 |
| msa-readinto | 1 | 4.9499 | 1.3955× | 1110.2 | 25.10 | 0.02317 | 1.063 |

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
| dockq_protein_protein_w | 1 | Native | 0.94703 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94554 | -0.00149 | single target |
| dockq_protein_protein_w | 1 | msa-readinto | 0.94593 | -0.00110 | single target |
| gdt_ts | 4 | Native | 0.91502 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91486 | -0.00016 | -0.00138, +0.00091 |
| gdt_ts | 4 | msa-readinto | 0.91588 | +0.00086 | -0.00046, +0.00171 |
| lddt_inter_protein_ligand | 1 | Native | 0.86591 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86480 | -0.00111 | single target |
| lddt_inter_protein_ligand | 1 | msa-readinto | 0.85220 | -0.01372 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95413 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94843 | -0.00570 | single target |
| lddt_inter_protein_protein | 1 | msa-readinto | 0.94855 | -0.00558 | single target |
| lddt_intra_complex | 3 | Native | 0.94443 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94483 | +0.00040 | -0.00022, +0.00143 |
| lddt_intra_complex | 3 | msa-readinto | 0.94510 | +0.00067 | +0.00004, +0.00106 |
| lddt_intra_dna | 1 | Native | 0.76439 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76545 | +0.00106 | single target |
| lddt_intra_dna | 1 | msa-readinto | 0.76589 | +0.00150 | single target |
| lddt_intra_protein | 1 | Native | 0.98274 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98251 | -0.00022 | single target |
| lddt_intra_protein | 1 | msa-readinto | 0.98255 | -0.00019 | single target |
| lddt_intra_rna | 1 | Native | 0.95868 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95844 | -0.00024 | single target |
| lddt_intra_rna | 1 | msa-readinto | 0.95874 | +0.00006 | single target |
| rasa | 1 | Native | 0.54188 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54025 | -0.00163 | single target |
| rasa | 1 | msa-readinto | 0.54206 | +0.00018 | single target |
| rmsd | 4 | Native | 1.01546 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.00746 | -0.00799 | -0.01437, -0.00067 |
| rmsd | 4 | msa-readinto | 1.00970 | -0.00576 | -0.01042, +0.00024 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 48789 | 375.8 | 84.2 | 43.4 | 23.96 | 1980 | 2619 | 67 | 0.0 | 10.8 |
| native-1 | timed | 45377 | 414.0 | 84.8 | 46.4 | 26.47 | 1980 | 2619 | 68 | 0.0 | 2.3 |
| cueq-1 | warmup | 30865 | 284.2 | 68.2 | 24.3 | 22.28 | 1980 | 2619 | 64 | 0.0 | 18.7 |
| cueq-1 | timed | 27482 | 331.4 | 75.3 | 30.7 | 26.39 | 1980 | 2619 | 65 | 0.0 | 7.5 |
| candidate-1 | warmup | 30077 | 293.5 | 66.0 | 24.9 | 22.22 | 1980 | 2619 | 64 | 0.0 | 10.7 |
| candidate-1 | timed | 26973 | 340.6 | 74.8 | 31.8 | 26.40 | 1980 | 2619 | 66 | 0.0 | 4.5 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22742 | 85.0 | 10.1 | 151.0 | 0.20 | 0.24 |
| native-1 | 1 | 22636 | 84.7 | 10.2 | 151.3 | 0.21 | 0.25 |
| cueq-1 | 0 | 13777 | 76.0 | 11.3 | 151.9 | 0.01 | 0.14 |
| cueq-1 | 1 | 13706 | 74.5 | 11.4 | 152.0 | 0.01 | 0.15 |
| candidate-1 | 0 | 13515 | 75.7 | 11.1 | 149.3 | 0.00 | 0.14 |
| candidate-1 | 1 | 13458 | 73.9 | 11.3 | 150.1 | 0.00 | 0.15 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -40.56% | +68.23% |
| cuEq | -1.85% | +1.89% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
