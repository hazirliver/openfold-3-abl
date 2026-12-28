# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +59.47% | +0.018 | +0.00137 |
| cuEq | +46.01% | +0.000 | +0.00488 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.2727 | 1.0000× | 664.3 | 25.08 | 0 | 1.033 |
| cuEq | 1 | 7.5745 | 1.0922× | 725.5 | 25.10 | 0.023425 | 1.175 |
| prefetch-8 | 1 | 5.1877 | 1.5947× | 1059.3 | 25.10 | 0.038241 | 1.053 |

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
| dockq_protein_protein_w | 1 | Native | 0.95066 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94860 | -0.00207 | single target |
| dockq_protein_protein_w | 1 | prefetch-8 | 0.95066 | -0.00000 | single target |
| gdt_ts | 4 | Native | 0.91159 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91072 | -0.00088 | -0.00212, +0.00026 |
| gdt_ts | 4 | prefetch-8 | 0.91052 | -0.00107 | -0.00162, -0.00036 |
| lddt_inter_protein_ligand | 1 | Native | 0.83847 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.84102 | +0.00255 | single target |
| lddt_inter_protein_ligand | 1 | prefetch-8 | 0.84001 | +0.00154 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95461 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94398 | -0.01064 | single target |
| lddt_inter_protein_protein | 1 | prefetch-8 | 0.96170 | +0.00709 | single target |
| lddt_intra_complex | 3 | Native | 0.94444 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94232 | -0.00212 | -0.00394, -0.00083 |
| lddt_intra_complex | 3 | prefetch-8 | 0.94338 | -0.00106 | -0.00280, -0.00006 |
| lddt_intra_dna | 1 | Native | 0.76996 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76804 | -0.00191 | single target |
| lddt_intra_dna | 1 | prefetch-8 | 0.76968 | -0.00028 | single target |
| lddt_intra_protein | 1 | Native | 0.98573 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98171 | -0.00402 | single target |
| lddt_intra_protein | 1 | prefetch-8 | 0.98232 | -0.00341 | single target |
| lddt_intra_rna | 1 | Native | 0.95395 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95255 | -0.00140 | single target |
| lddt_intra_rna | 1 | prefetch-8 | 0.95345 | -0.00049 | single target |
| rasa | 1 | Native | 0.54822 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54986 | +0.00164 | single target |
| rasa | 1 | prefetch-8 | 0.55117 | +0.00294 | single target |
| rmsd | 4 | Native | 1.03690 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.04096 | +0.00405 | +0.00105, +0.00706 |
| rmsd | 4 | prefetch-8 | 1.04037 | +0.00346 | +0.00142, +0.00551 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 48901 | 356.3 | 81.7 | 35.3 | 24.13 | 1980 | 2619 | 61 | 0.0 | 12.4 |
| native-1 | timed | 47310 | 357.5 | 86.0 | 38.5 | 26.47 | 1980 | 2619 | 64 | 0.0 | 4.3 |
| cueq-1 | warmup | 32295 | 260.3 | 71.4 | 20.0 | 22.70 | 1980 | 2619 | 54 | 0.0 | 13.0 |
| cueq-1 | timed | 31422 | 260.2 | 81.1 | 21.3 | 26.40 | 1980 | 2619 | 56 | 0.0 | 8.5 |
| candidate-1 | warmup | 30067 | 277.7 | 68.4 | 24.7 | 22.34 | 1980 | 2619 | 56 | 0.0 | 18.3 |
| candidate-1 | timed | 26918 | 326.5 | 76.2 | 30.5 | 26.39 | 1980 | 2619 | 61 | 0.0 | 5.2 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 23902 | 85.7 | 9.6 | 147.8 | 0.00 | 0.15 |
| native-1 | 1 | 23408 | 86.4 | 9.7 | 147.8 | 0.00 | 0.14 |
| cueq-1 | 0 | 15805 | 81.6 | 9.9 | 148.6 | 0.02 | 0.15 |
| cueq-1 | 1 | 15617 | 80.5 | 10.0 | 148.9 | 0.01 | 0.14 |
| candidate-1 | 0 | 13566 | 75.9 | 11.2 | 152.8 | 0.00 | 0.15 |
| candidate-1 | 1 | 13351 | 76.5 | 11.5 | 152.4 | 0.00 | 0.13 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -43.10% | +75.76% |
| cuEq | -14.33% | +16.73% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
