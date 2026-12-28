# OpenFold3 · 384 tokens · 2×4 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +36.93% | +0.018 | -0.00263 |
| cuEq | +24.05% | +0.000 | -0.00277 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.6105 | 1.0000× | 360.8 | 24.18 | 0 | 1.071 |
| cuEq | 1 | 6.8947 | 1.1038× | 398.3 | 24.20 | 0.042051 | 1.192 |
| prefetch-4 | 1 | 5.5579 | 1.3693× | 494.1 | 24.20 | 0.052119 | 1.157 |

## Candidate evidence

Candidate prefetch-4 · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/data/framework/data_module.py`

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| prefetch-4 | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95111 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95065 | -0.00046 | single target |
| dockq_protein_protein_w | 1 | prefetch-4 | 0.95087 | -0.00024 | single target |
| gdt_ts | 4 | Native | 0.91304 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91129 | -0.00175 | -0.00672, +0.00143 |
| gdt_ts | 4 | prefetch-4 | 0.91437 | +0.00133 | +0.00042, +0.00193 |
| lddt_inter_protein_ligand | 1 | Native | 0.85634 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.84798 | -0.00836 | single target |
| lddt_inter_protein_ligand | 1 | prefetch-4 | 0.86100 | +0.00466 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95317 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95300 | -0.00016 | single target |
| lddt_inter_protein_protein | 1 | prefetch-4 | 0.94815 | -0.00501 | single target |
| lddt_intra_complex | 3 | Native | 0.94399 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94359 | -0.00040 | -0.00098, +0.00006 |
| lddt_intra_complex | 3 | prefetch-4 | 0.94172 | -0.00227 | -0.00586, -0.00006 |
| lddt_intra_dna | 1 | Native | 0.76894 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76881 | -0.00013 | single target |
| lddt_intra_dna | 1 | prefetch-4 | 0.76901 | +0.00007 | single target |
| lddt_intra_protein | 1 | Native | 0.98650 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98666 | +0.00016 | single target |
| lddt_intra_protein | 1 | prefetch-4 | 0.98044 | -0.00606 | single target |
| lddt_intra_rna | 1 | Native | 0.95187 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95146 | -0.00042 | single target |
| lddt_intra_rna | 1 | prefetch-4 | 0.95177 | -0.00010 | single target |
| rasa | 1 | Native | 0.54693 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55716 | +0.01023 | single target |
| rasa | 1 | prefetch-4 | 0.54355 | -0.00339 | single target |
| rmsd | 4 | Native | 1.03436 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.03521 | +0.00086 | -0.01551, +0.01856 |
| rmsd | 4 | prefetch-4 | 1.02914 | -0.00522 | -0.01332, +0.00261 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23725 | 393.4 | 85.1 | 45.1 | 24.51 | 1980 | 2619 | 68 | 0.0 | 7.3 |
| native-1 | timed | 23187 | 380.0 | 85.7 | 41.7 | 26.53 | 1980 | 2619 | 70 | 0.0 | 3.6 |
| cueq-1 | warmup | 15685 | 271.6 | 69.2 | 23.1 | 22.77 | 1980 | 2619 | 67 | 0.0 | 15.6 |
| cueq-1 | timed | 15274 | 276.7 | 79.5 | 23.7 | 26.36 | 1980 | 2619 | 68 | 0.0 | 9.5 |
| candidate-1 | warmup | 14360 | 300.1 | 65.2 | 26.0 | 22.46 | 1980 | 2619 | 66 | 0.0 | 9.5 |
| candidate-1 | timed | 13954 | 312.2 | 76.9 | 28.2 | 26.36 | 1980 | 2619 | 69 | 0.0 | 7.1 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 11431 | 84.5 | 5.2 | 85.4 | 0.29 | 0.23 |
| native-1 | 1 | 11755 | 86.9 | 5.1 | 85.2 | 0.17 | 0.23 |
| cueq-1 | 0 | 7493 | 77.1 | 5.4 | 85.9 | 0.15 | 0.14 |
| cueq-1 | 1 | 7781 | 81.9 | 5.3 | 85.2 | 0.02 | 0.14 |
| candidate-1 | 0 | 6861 | 75.4 | 5.9 | 86.7 | 0.39 | 0.38 |
| candidate-1 | 1 | 7094 | 78.5 | 5.7 | 85.8 | 0.24 | 0.26 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -39.82% | +66.16% |
| cuEq | -8.64% | +9.46% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
