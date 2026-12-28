# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +46.58% | +0.018 | -0.00057 |
| cuEq | +35.73% | +0.000 | +0.00037 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.5363 | 1.0000× | 646.0 | 24.69 | 0 | 1.079 |
| cuEq | 1 | 7.9044 | 1.0799× | 697.6 | 24.71 | 0.020524 | 1.046 |
| prefetch-8 | 1 | 5.8237 | 1.4658× | 946.8 | 24.71 | 0.020716 | 1.065 |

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

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94650 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94731 | +0.00081 | single target |
| dockq_protein_protein_w | 1 | prefetch-8 | 0.94600 | -0.00051 | single target |
| gdt_ts | 4 | Native | 0.91231 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91397 | +0.00166 | -0.00163, +0.00531 |
| gdt_ts | 4 | prefetch-8 | 0.91395 | +0.00164 | -0.00017, +0.00345 |
| lddt_inter_protein_ligand | 1 | Native | 0.86812 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86053 | -0.00759 | single target |
| lddt_inter_protein_ligand | 1 | prefetch-8 | 0.86244 | -0.00568 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94970 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95038 | +0.00069 | single target |
| lddt_inter_protein_protein | 1 | prefetch-8 | 0.95079 | +0.00109 | single target |
| lddt_intra_complex | 3 | Native | 0.94485 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94454 | -0.00031 | -0.00097, +0.00103 |
| lddt_intra_complex | 3 | prefetch-8 | 0.94523 | +0.00038 | +0.00003, +0.00060 |
| lddt_intra_dna | 1 | Native | 0.76588 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76828 | +0.00240 | single target |
| lddt_intra_dna | 1 | prefetch-8 | 0.76481 | -0.00107 | single target |
| lddt_intra_protein | 1 | Native | 0.98299 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98218 | -0.00081 | single target |
| lddt_intra_protein | 1 | prefetch-8 | 0.98362 | +0.00063 | single target |
| lddt_intra_rna | 1 | Native | 0.95655 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95661 | +0.00006 | single target |
| lddt_intra_rna | 1 | prefetch-8 | 0.95750 | +0.00095 | single target |
| rasa | 1 | Native | 0.54867 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54793 | -0.00074 | single target |
| rasa | 1 | prefetch-8 | 0.54526 | -0.00341 | single target |
| rmsd | 4 | Native | 1.02469 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02086 | -0.00382 | -0.02497, +0.01175 |
| rmsd | 4 | prefetch-8 | 1.01723 | -0.00746 | -0.01546, +0.00055 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 52860 | 360.0 | 85.2 | 36.5 | 24.38 | 1980 | 2619 | 66 | 0.0 | 7.7 |
| native-1 | timed | 49334 | 362.6 | 86.2 | 38.0 | 26.51 | 1980 | 2619 | 66 | 0.0 | 3.1 |
| cueq-1 | warmup | 35977 | 253.2 | 74.1 | 18.3 | 23.05 | 1980 | 2619 | 63 | 0.0 | 12.3 |
| cueq-1 | timed | 32953 | 260.5 | 81.6 | 20.5 | 26.46 | 1980 | 2619 | 64 | 0.0 | 8.6 |
| candidate-1 | warmup | 32176 | 281.7 | 68.9 | 24.0 | 22.50 | 1980 | 2619 | 64 | 0.0 | 17.3 |
| candidate-1 | timed | 28902 | 311.2 | 77.1 | 27.4 | 26.45 | 1980 | 2619 | 65 | 0.0 | 13.3 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 24517 | 86.3 | 9.6 | 148.0 | 0.00 | 0.14 |
| native-1 | 1 | 24816 | 86.2 | 9.9 | 148.7 | 0.16 | 0.22 |
| cueq-1 | 0 | 16236 | 82.4 | 9.9 | 148.8 | 0.01 | 0.15 |
| cueq-1 | 1 | 16717 | 80.7 | 10.1 | 150.1 | 0.01 | 0.14 |
| candidate-1 | 0 | 14303 | 78.2 | 11.0 | 152.6 | 0.00 | 0.15 |
| candidate-1 | 1 | 14599 | 76.0 | 11.3 | 153.3 | 0.00 | 0.15 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -41.42% | +70.69% |
| cuEq | -12.30% | +14.02% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
