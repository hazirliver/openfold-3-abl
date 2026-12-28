# OpenFold3 · 640 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +127.11% | -0.543 | -0.00071 |
| cuEq | +8.97% | -0.046 | -0.00062 |
| TPF both | +5.13% | -0.543 | -0.00038 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 20.2059 | 1.0000× | 396.9 | 47.23 | 0 | 0.9216 |
| cuEq | 1 | 9.6954 | 2.0841× | 827.2 | 46.74 | 0.018915 | 0.9333 |
| TPF both | 1 | 9.3535 | 2.1602× | 857.4 | 47.23 | 0.0096186 | 1.001 |
| hybrid-attn | 1 | 8.8970 | 2.2711× | 901.4 | 46.69 | 0.019529 | 0.9636 |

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
| TPF both | 1 | 600 / 16 | 600 / 16 |
| hybrid-attn | 1 | 600 / 0 | 600 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94671 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94495 | -0.00176 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94474 | -0.00197 | single target |
| dockq_protein_protein_w | 1 | hybrid-attn | 0.94616 | -0.00055 | single target |
| gdt_ts | 4 | Native | 0.91415 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91443 | +0.00027 | -0.00184, +0.00257 |
| gdt_ts | 4 | TPF both | 0.91419 | +0.00004 | -0.00096, +0.00056 |
| gdt_ts | 4 | hybrid-attn | 0.91462 | +0.00047 | -0.00157, +0.00317 |
| lddt_inter_protein_ligand | 1 | Native | 0.85517 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86184 | +0.00667 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86496 | +0.00979 | single target |
| lddt_inter_protein_ligand | 1 | hybrid-attn | 0.86213 | +0.00696 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95460 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95055 | -0.00405 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94873 | -0.00587 | single target |
| lddt_inter_protein_protein | 1 | hybrid-attn | 0.94846 | -0.00614 | single target |
| lddt_intra_complex | 3 | Native | 0.94533 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94487 | -0.00045 | -0.00104, -0.00011 |
| lddt_intra_complex | 3 | TPF both | 0.94513 | -0.00020 | -0.00099, +0.00023 |
| lddt_intra_complex | 3 | hybrid-attn | 0.94470 | -0.00063 | -0.00127, -0.00009 |
| lddt_intra_dna | 1 | Native | 0.76861 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76559 | -0.00302 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76809 | -0.00052 | single target |
| lddt_intra_dna | 1 | hybrid-attn | 0.76593 | -0.00268 | single target |
| lddt_intra_protein | 1 | Native | 0.98346 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98303 | -0.00043 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98362 | +0.00016 | single target |
| lddt_intra_protein | 1 | hybrid-attn | 0.98293 | -0.00052 | single target |
| lddt_intra_rna | 1 | Native | 0.95833 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95819 | -0.00014 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95850 | +0.00017 | single target |
| lddt_intra_rna | 1 | hybrid-attn | 0.95754 | -0.00079 | single target |
| rasa | 1 | Native | 0.54283 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54586 | +0.00303 | single target |
| rasa | 1 | TPF both | 0.54178 | -0.00104 | single target |
| rasa | 1 | hybrid-attn | 0.54585 | +0.00302 | single target |
| rmsd | 4 | Native | 1.02469 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.01705 | -0.00764 | -0.02865, +0.00955 |
| rmsd | 4 | TPF both | 1.02088 | -0.00381 | -0.00971, +0.00156 |
| rmsd | 4 | hybrid-attn | 1.01378 | -0.01092 | -0.03439, +0.00335 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 172323 | 471.7 | 94.0 | 59.5 | 52.80 | 1980 | 2619 | 71 | 0.0 | 5.8 |
| native-1 | timed | 156856 | 485.1 | 94.9 | 63.0 | 55.91 | 1980 | 2619 | 72 | 0.0 | 0.8 |
| cueq-1 | warmup | 75871 | 404.4 | 84.0 | 39.8 | 36.29 | 1980 | 2619 | 70 | 0.0 | 10.0 |
| cueq-1 | timed | 68801 | 443.1 | 88.4 | 44.1 | 44.50 | 1980 | 2619 | 72 | 0.0 | 2.8 |
| turbo-1 | warmup | 72956 | 408.1 | 86.5 | 46.1 | 51.90 | 1980 | 2619 | 71 | 0.0 | 13.9 |
| turbo-1 | timed | 66961 | 447.1 | 88.0 | 51.4 | 57.22 | 1980 | 2619 | 72 | 0.0 | 2.7 |
| candidate-1 | warmup | 68813 | 403.9 | 85.2 | 42.1 | 37.46 | 1980 | 2619 | 70 | 0.0 | 14.0 |
| candidate-1 | timed | 62678 | 440.1 | 87.8 | 48.2 | 44.49 | 1980 | 2619 | 72 | 0.0 | 2.5 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 78170 | 94.8 | 8.2 | 150.7 | 0.07 | 0.19 |
| native-1 | 1 | 78686 | 95.0 | 8.2 | 152.0 | 0.07 | 0.18 |
| cueq-1 | 0 | 34333 | 88.1 | 9.9 | 153.4 | 0.14 | 0.22 |
| cueq-1 | 1 | 34468 | 88.6 | 10.1 | 153.9 | 0.14 | 0.21 |
| turbo-1 | 0 | 33374 | 88.5 | 10.0 | 154.0 | 0.00 | 0.14 |
| turbo-1 | 1 | 33587 | 87.5 | 10.3 | 154.3 | 0.01 | 0.14 |
| candidate-1 | 0 | 31257 | 88.4 | 10.2 | 153.6 | 0.15 | 0.22 |
| candidate-1 | 1 | 31421 | 87.2 | 10.5 | 154.5 | 0.15 | 0.21 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -60.04% | +150.26% |
| cuEq | -8.90% | +9.77% |
| TPF both | -6.40% | +6.83% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

native-1 · timed thermal slowdown ranks none · software power cap ranks 11.

cueq-1 · timed thermal slowdown ranks none · software power cap ranks 0.

turbo-1 · timed thermal slowdown ranks none · software power cap ranks 0.

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 0.
