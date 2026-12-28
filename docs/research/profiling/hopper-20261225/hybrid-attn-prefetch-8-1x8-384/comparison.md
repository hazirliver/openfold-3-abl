# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +34.21% | +0.001 | -0.00087 |
| cuEq | +1.89% | -0.016 | -0.00288 |
| TPF both | +0.14% | +0.001 | -0.00275 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8620 | 1.0000× | 400.2 | 24.18 | 0 | 1.094 |
| cuEq | 1 | 5.2096 | 1.3172× | 527.1 | 24.20 | 0.055863 | 1.107 |
| TPF both | 1 | 5.1198 | 1.3403× | 536.3 | 24.18 | 0.060525 | 1.106 |
| hybrid-attn | 1 | 5.1129 | 1.3421× | 537.1 | 24.18 | 0.046999 | 1.131 |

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

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95067 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95064 | -0.00004 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.95097 | +0.00029 | single target |
| dockq_protein_protein_w | 1 | hybrid-attn | 0.95078 | +0.00010 | single target |
| gdt_ts | 4 | Native | 0.91428 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91121 | -0.00308 | -0.00753, -0.00008 |
| gdt_ts | 4 | TPF both | 0.90908 | -0.00520 | -0.01497, -0.00013 |
| gdt_ts | 4 | hybrid-attn | 0.91182 | -0.00246 | -0.00772, +0.00034 |
| lddt_inter_protein_ligand | 1 | Native | 0.87000 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.85509 | -0.01491 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.85836 | -0.01165 | single target |
| lddt_inter_protein_ligand | 1 | hybrid-attn | 0.86230 | -0.00771 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94598 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95221 | +0.00623 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95458 | +0.00860 | single target |
| lddt_inter_protein_protein | 1 | hybrid-attn | 0.94633 | +0.00035 | single target |
| lddt_intra_complex | 3 | Native | 0.94290 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94402 | +0.00112 | -0.00178, +0.00470 |
| lddt_intra_complex | 3 | TPF both | 0.94377 | +0.00087 | -0.00222, +0.00424 |
| lddt_intra_complex | 3 | hybrid-attn | 0.94254 | -0.00036 | -0.00179, +0.00060 |
| lddt_intra_dna | 1 | Native | 0.77073 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76907 | -0.00166 | single target |
| lddt_intra_dna | 1 | TPF both | 0.77203 | +0.00130 | single target |
| lddt_intra_dna | 1 | hybrid-attn | 0.76874 | -0.00198 | single target |
| lddt_intra_protein | 1 | Native | 0.98162 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98645 | +0.00483 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98596 | +0.00434 | single target |
| lddt_intra_protein | 1 | hybrid-attn | 0.98218 | +0.00056 | single target |
| lddt_intra_rna | 1 | Native | 0.95166 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95221 | +0.00055 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95273 | +0.00107 | single target |
| lddt_intra_rna | 1 | hybrid-attn | 0.95167 | +0.00000 | single target |
| rasa | 1 | Native | 0.54473 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55339 | +0.00866 | single target |
| rasa | 1 | TPF both | 0.54337 | -0.00135 | single target |
| rasa | 1 | hybrid-attn | 0.54449 | -0.00024 | single target |
| rmsd | 4 | Native | 1.03214 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.03671 | +0.00456 | -0.00135, +0.01048 |
| rmsd | 4 | TPF both | 1.04842 | +0.01628 | -0.00239, +0.05224 |
| rmsd | 4 | hybrid-attn | 1.03099 | -0.00115 | -0.00556, +0.00455 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24324 | 414.2 | 86.0 | 48.4 | 24.23 | 1980 | 2619 | 70 | 0.0 | 6.6 |
| native-1 | timed | 23049 | 415.7 | 81.7 | 44.1 | 26.31 | 1980 | 2619 | 70 | 0.0 | 2.9 |
| cueq-1 | warmup | 14899 | 314.7 | 65.0 | 29.2 | 22.19 | 1980 | 2619 | 68 | 0.0 | 10.7 |
| cueq-1 | timed | 14055 | 333.8 | 74.2 | 31.2 | 26.14 | 1980 | 2619 | 69 | 0.0 | 5.9 |
| turbo-1 | warmup | 14263 | 327.0 | 75.5 | 34.8 | 24.33 | 1980 | 2619 | 67 | 0.0 | 12.1 |
| turbo-1 | timed | 13795 | 340.9 | 75.8 | 33.5 | 26.41 | 1980 | 2619 | 68 | 0.0 | 3.6 |
| candidate-1 | warmup | 13831 | 320.6 | 71.9 | 27.6 | 22.70 | 1980 | 2619 | 68 | 0.0 | 18.1 |
| candidate-1 | timed | 13379 | 328.1 | 75.2 | 30.6 | 26.13 | 1980 | 2619 | 68 | 0.0 | 7.8 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 23049 | 81.7 | 10.3 | 151.2 | 0.01 | 0.14 |
| cueq-1 | 0 | 14055 | 74.2 | 11.5 | 152.2 | 0.01 | 0.14 |
| turbo-1 | 0 | 13795 | 75.8 | 11.6 | 152.0 | 0.02 | 0.14 |
| candidate-1 | 0 | 13379 | 75.2 | 11.6 | 152.6 | 0.26 | 0.28 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -41.96% | +72.28% |
| cuEq | -4.81% | +5.06% |
| TPF both | -3.02% | +3.11% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
