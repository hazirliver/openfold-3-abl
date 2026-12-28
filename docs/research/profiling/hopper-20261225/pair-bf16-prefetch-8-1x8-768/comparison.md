# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +178.72% | -9.442 | -0.00095 |
| Hybrid attention | +5.46% | +0.000 | +0.00063 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5373 | 1.0000× | 147.5 | 69.12 | 0 | 0.9926 |
| Hybrid attention | 1 | 11.5544 | 2.6429× | 389.9 | 59.68 | 0.045178 | 0.9781 |
| pair-bf16 | 1 | 10.9564 | 2.7872× | 411.2 | 59.68 | 0.02722 | 1.009 |

## Candidate evidence

Candidate pair-bf16 · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/latent/base_blocks.py`

First-batch calls to openfold3.core.model.latent.base_blocks:_PairLayerNorm._fused on rank zero by round were [492].

First-batch calls to openfold3.core.model.latent.base_blocks:_PairLayerNorm._direct on rank zero by round were [468].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid attention | 1 | 360 / 0 | 360 / 16 |
| pair-bf16 | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94633 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid attention | 0.91723 | -0.02910 | single target |
| dockq_protein_protein_w | 1 | pair-bf16 | 0.91664 | -0.02969 | single target |
| gdt_ts | 4 | Native | 0.91587 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid attention | 0.91613 | +0.00026 | -0.00021, +0.00072 |
| gdt_ts | 4 | pair-bf16 | 0.91403 | -0.00184 | -0.00402, +0.00010 |
| lddt_inter_protein_ligand | 1 | Native | 0.87084 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid attention | 0.86451 | -0.00633 | single target |
| lddt_inter_protein_ligand | 1 | pair-bf16 | 0.86418 | -0.00666 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94889 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid attention | 0.94549 | -0.00340 | single target |
| lddt_inter_protein_protein | 1 | pair-bf16 | 0.94799 | -0.00090 | single target |
| lddt_intra_complex | 3 | Native | 0.94501 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid attention | 0.94424 | -0.00077 | -0.00209, +0.00000 |
| lddt_intra_complex | 3 | pair-bf16 | 0.94461 | -0.00041 | -0.00100, +0.00021 |
| lddt_intra_dna | 1 | Native | 0.76587 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid attention | 0.76709 | +0.00122 | single target |
| lddt_intra_dna | 1 | pair-bf16 | 0.76576 | -0.00011 | single target |
| lddt_intra_protein | 1 | Native | 0.98321 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid attention | 0.98105 | -0.00216 | single target |
| lddt_intra_protein | 1 | pair-bf16 | 0.98232 | -0.00089 | single target |
| lddt_intra_rna | 1 | Native | 0.95724 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid attention | 0.95752 | +0.00028 | single target |
| lddt_intra_rna | 1 | pair-bf16 | 0.95758 | +0.00033 | single target |
| rasa | 1 | Native | 0.53879 | +0.00000 | single target |
| rasa | 1 | Hybrid attention | 0.54260 | +0.00382 | single target |
| rasa | 1 | pair-bf16 | 0.54091 | +0.00212 | single target |
| rmsd | 4 | Native | 1.00574 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid attention | 1.00734 | +0.00161 | -0.00486, +0.00990 |
| rmsd | 4 | pair-bf16 | 1.01744 | +0.01170 | -0.00127, +0.03502 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 124980 | 484.6 | 96.3 | 65.2 | 76.83 | 1980 | 2619 | 60 | 0.0 | 1.5 |
| native-1 | timed | 119961 | 491.8 | 97.2 | 67.2 | 79.04 | 1980 | 2619 | 61 | 0.0 | 0.4 |
| turbo-1 | warmup | 45583 | 461.4 | 89.3 | 50.9 | 48.01 | 1980 | 2619 | 62 | 0.0 | 4.5 |
| turbo-1 | timed | 43965 | 476.5 | 91.9 | 53.9 | 56.28 | 1980 | 2619 | 63 | 0.0 | 1.9 |
| candidate-1 | warmup | 43086 | 448.9 | 87.4 | 50.9 | 47.64 | 1980 | 2619 | 62 | 0.0 | 7.8 |
| candidate-1 | timed | 41470 | 472.3 | 90.7 | 54.2 | 56.28 | 1980 | 2619 | 63 | 0.0 | 1.8 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 119961 | 97.2 | 7.7 | 150.6 | 0.15 | 0.17 |
| turbo-1 | 0 | 43965 | 91.9 | 9.6 | 153.9 | 0.19 | 0.20 |
| candidate-1 | 0 | 41470 | 90.7 | 9.8 | 154.0 | 0.27 | 0.20 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -65.43% | +189.28% |
| Hybrid attention | -5.68% | +6.02% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

turbo-1 · timed thermal slowdown ranks none · software power cap ranks 0.

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 0, 4.
