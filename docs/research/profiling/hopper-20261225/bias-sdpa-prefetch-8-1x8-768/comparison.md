# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +173.32% | -9.442 | +0.00205 |
| Hybrid attention | +3.29% | +0.000 | +0.00043 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5588 | 1.0000× | 147.4 | 69.12 | 0 | 0.9924 |
| Hybrid attention | 1 | 11.5490 | 2.6460× | 390.1 | 59.68 | 0.043365 | 1.043 |
| bias-sdpa | 1 | 11.1806 | 2.7332× | 402.9 | 59.68 | 0.017066 | 1.005 |

## Candidate evidence

Candidate bias-sdpa · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/primitives/attention.py`

First-batch calls to openfold3.core.model.primitives.attention:_shared_sdpa on rank zero by round were [48].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid attention | 1 | 360 / 0 | 360 / 16 |
| bias-sdpa | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94629 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid attention | 0.91576 | -0.03052 | single target |
| dockq_protein_protein_w | 1 | bias-sdpa | 0.91653 | -0.02976 | single target |
| gdt_ts | 4 | Native | 0.91428 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid attention | 0.91524 | +0.00095 | +0.00019, +0.00187 |
| gdt_ts | 4 | bias-sdpa | 0.91633 | +0.00204 | -0.00016, +0.00425 |
| lddt_inter_protein_ligand | 1 | Native | 0.86249 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid attention | 0.86529 | +0.00281 | single target |
| lddt_inter_protein_ligand | 1 | bias-sdpa | 0.86978 | +0.00730 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94793 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid attention | 0.95368 | +0.00575 | single target |
| lddt_inter_protein_protein | 1 | bias-sdpa | 0.95550 | +0.00757 | single target |
| lddt_intra_complex | 3 | Native | 0.94450 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid attention | 0.94459 | +0.00009 | -0.00020, +0.00037 |
| lddt_intra_complex | 3 | bias-sdpa | 0.94456 | +0.00006 | -0.00094, +0.00088 |
| lddt_intra_dna | 1 | Native | 0.76882 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid attention | 0.76665 | -0.00217 | single target |
| lddt_intra_dna | 1 | bias-sdpa | 0.76801 | -0.00081 | single target |
| lddt_intra_protein | 1 | Native | 0.98242 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid attention | 0.98201 | -0.00041 | single target |
| lddt_intra_protein | 1 | bias-sdpa | 0.98114 | -0.00129 | single target |
| lddt_intra_rna | 1 | Native | 0.95744 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid attention | 0.95735 | -0.00009 | single target |
| lddt_intra_rna | 1 | bias-sdpa | 0.95733 | -0.00010 | single target |
| rasa | 1 | Native | 0.54144 | +0.00000 | single target |
| rasa | 1 | Hybrid attention | 0.54193 | +0.00049 | single target |
| rasa | 1 | bias-sdpa | 0.53845 | -0.00299 | single target |
| rmsd | 4 | Native | 1.01280 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid attention | 1.01297 | +0.00018 | -0.00624, +0.00701 |
| rmsd | 4 | bias-sdpa | 1.00452 | -0.00827 | -0.01421, -0.00233 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 125020 | 482.8 | 96.5 | 65.6 | 76.83 | 1980 | 2619 | 60 | 0.0 | 1.5 |
| native-1 | timed | 119973 | 491.3 | 97.0 | 66.9 | 79.04 | 1980 | 2619 | 61 | 0.0 | 0.5 |
| turbo-1 | warmup | 45682 | 459.1 | 90.5 | 51.9 | 48.02 | 1980 | 2619 | 62 | 0.0 | 4.7 |
| turbo-1 | timed | 43942 | 476.2 | 91.3 | 53.8 | 56.28 | 1980 | 2619 | 63 | 0.0 | 2.0 |
| candidate-1 | warmup | 44263 | 453.4 | 89.3 | 47.8 | 47.97 | 1980 | 2619 | 62 | 0.0 | 5.8 |
| candidate-1 | timed | 42558 | 475.7 | 91.0 | 49.9 | 56.27 | 1980 | 2619 | 63 | 0.1 | 1.4 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 119973 | 97.0 | 7.7 | 150.6 | 0.11 | 0.17 |
| turbo-1 | 0 | 43942 | 91.3 | 9.6 | 153.9 | 0.28 | 0.21 |
| candidate-1 | 0 | 42558 | 91.0 | 9.7 | 153.5 | 0.26 | 0.21 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -64.53% | +181.90% |
| Hybrid attention | -3.15% | +3.25% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 0, 2, 4.
