# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +149.61% | -19.971 | +0.00114 |
| cuEq | +5.16% | -10.594 | +0.00023 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5794 | 1.0000× | 147.3 | 69.12 | 0 | 0.979 |
| cuEq | 1 | 12.8832 | 2.3736× | 349.7 | 59.74 | 0.017939 | 1.008 |
| loss-compile | 1 | 12.2510 | 2.4961× | 367.7 | 49.15 | 0.033858 | 0.9791 |

## Candidate evidence

Candidate loss-compile · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/loss/diffusion.py`

First-batch calls to openfold3.core.loss.diffusion:_prepare_lddt_reuse on rank zero by round were [1].

First-batch calls to openfold3.core.loss.diffusion:_compiled_lddt_chunk on rank zero by round were [32].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| loss-compile | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94534 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.91588 | -0.02946 | single target |
| dockq_protein_protein_w | 1 | loss-compile | 0.91756 | -0.02778 | single target |
| gdt_ts | 4 | Native | 0.91538 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91369 | -0.00169 | -0.00306, -0.00031 |
| gdt_ts | 4 | loss-compile | 0.91681 | +0.00143 | -0.00021, +0.00448 |
| lddt_inter_protein_ligand | 1 | Native | 0.86808 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86465 | -0.00342 | single target |
| lddt_inter_protein_ligand | 1 | loss-compile | 0.86388 | -0.00420 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94743 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95246 | +0.00504 | single target |
| lddt_inter_protein_protein | 1 | loss-compile | 0.95246 | +0.00504 | single target |
| lddt_intra_complex | 3 | Native | 0.94516 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94436 | -0.00080 | -0.00159, -0.00034 |
| lddt_intra_complex | 3 | loss-compile | 0.94480 | -0.00036 | -0.00099, +0.00009 |
| lddt_intra_dna | 1 | Native | 0.76747 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76793 | +0.00046 | single target |
| lddt_intra_dna | 1 | loss-compile | 0.76741 | -0.00006 | single target |
| lddt_intra_protein | 1 | Native | 0.98209 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98176 | -0.00033 | single target |
| lddt_intra_protein | 1 | loss-compile | 0.98208 | -0.00002 | single target |
| lddt_intra_rna | 1 | Native | 0.95746 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95728 | -0.00017 | single target |
| lddt_intra_rna | 1 | loss-compile | 0.95746 | +0.00000 | single target |
| rasa | 1 | Native | 0.53988 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54132 | +0.00143 | single target |
| rasa | 1 | loss-compile | 0.54321 | +0.00333 | single target |
| rmsd | 4 | Native | 1.01509 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.01922 | +0.00413 | +0.00171, +0.00655 |
| rmsd | 4 | loss-compile | 1.00496 | -0.01013 | -0.03682, +0.00439 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 127521 | 491.5 | 95.3 | 64.9 | 76.80 | 1980 | 2619 | 69 | 0.0 | 2.2 |
| native-1 | timed | 121891 | 498.6 | 96.9 | 66.9 | 79.04 | 1980 | 2619 | 69 | 0.0 | 0.6 |
| cueq-1 | warmup | 51514 | 452.7 | 86.1 | 45.3 | 45.79 | 1980 | 2619 | 70 | 0.0 | 6.5 |
| cueq-1 | timed | 49323 | 478.4 | 92.1 | 48.3 | 56.32 | 1980 | 2619 | 71 | 0.0 | 1.5 |
| candidate-1 | warmup | 53234 | 403.0 | 70.5 | 36.5 | 43.03 | 1980 | 2619 | 69 | 0.0 | 3.0 |
| candidate-1 | timed | 47925 | 490.4 | 92.0 | 48.4 | 50.15 | 1980 | 2619 | 70 | 0.0 | 2.1 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 121891 | 96.9 | 7.7 | 150.8 | 0.04 | 0.17 |
| cueq-1 | 0 | 49323 | 92.1 | 9.3 | 153.6 | 0.00 | 0.14 |
| candidate-1 | 0 | 47925 | 92.0 | 9.5 | 157.1 | 0.12 | 0.20 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -60.68% | +154.34% |
| cuEq | -2.83% | +2.92% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
