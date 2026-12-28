# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses turbo dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +200.49% | -20.036 | -0.00072 |
| Hybrid + ordered BF16 | +5.93% | -10.594 | +0.00010 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.5327 | 1.0000× | 147.6 | 69.12 | 0 | 0.9848 |
| Hybrid + ordered BF16 | 1 | 10.7633 | 2.8368× | 418.6 | 59.68 | 0.047044 | 0.9908 |
| Hybrid + ordered BF16 + compiled loss | 1 | 10.1608 | 3.0049× | 443.4 | 49.08 | 0.039416 | 1.022 |

## Candidate evidence

Candidate Hybrid + ordered BF16 + compiled loss · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/loss/diffusion.py`

First-batch calls to openfold3.core.loss.diffusion:_prepare_lddt_reuse on rank zero by round were [1].

First-batch calls to openfold3.core.loss.diffusion:_compiled_lddt_chunk on rank zero by round were [32].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Hybrid + ordered BF16 | 1 | 360 / 0 | 360 / 16 |
| Hybrid + ordered BF16 + compiled loss | 1 | 360 / 0 | 360 / 16 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.91682 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Hybrid + ordered BF16 | 0.91762 | +0.00081 | single target |
| dockq_protein_protein_w | 1 | Hybrid + ordered BF16 + compiled loss | 0.94497 | +0.02815 | single target |
| gdt_ts | 4 | Native | 0.91446 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Hybrid + ordered BF16 | 0.91394 | -0.00053 | -0.00215, +0.00055 |
| gdt_ts | 4 | Hybrid + ordered BF16 + compiled loss | 0.91532 | +0.00085 | -0.00010, +0.00221 |
| lddt_inter_protein_ligand | 1 | Native | 0.86378 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid + ordered BF16 | 0.87267 | +0.00889 | single target |
| lddt_inter_protein_ligand | 1 | Hybrid + ordered BF16 + compiled loss | 0.86928 | +0.00550 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95241 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Hybrid + ordered BF16 | 0.94537 | -0.00705 | single target |
| lddt_inter_protein_protein | 1 | Hybrid + ordered BF16 + compiled loss | 0.94700 | -0.00541 | single target |
| lddt_intra_complex | 3 | Native | 0.94513 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Hybrid + ordered BF16 | 0.94433 | -0.00080 | -0.00142, -0.00027 |
| lddt_intra_complex | 3 | Hybrid + ordered BF16 + compiled loss | 0.94511 | -0.00002 | -0.00128, +0.00141 |
| lddt_intra_dna | 1 | Native | 0.76833 | +0.00000 | single target |
| lddt_intra_dna | 1 | Hybrid + ordered BF16 | 0.76848 | +0.00015 | single target |
| lddt_intra_dna | 1 | Hybrid + ordered BF16 + compiled loss | 0.76560 | -0.00273 | single target |
| lddt_intra_protein | 1 | Native | 0.98214 | +0.00000 | single target |
| lddt_intra_protein | 1 | Hybrid + ordered BF16 | 0.98134 | -0.00080 | single target |
| lddt_intra_protein | 1 | Hybrid + ordered BF16 + compiled loss | 0.98356 | +0.00142 | single target |
| lddt_intra_rna | 1 | Native | 0.95733 | +0.00000 | single target |
| lddt_intra_rna | 1 | Hybrid + ordered BF16 | 0.95702 | -0.00031 | single target |
| lddt_intra_rna | 1 | Hybrid + ordered BF16 + compiled loss | 0.95722 | -0.00011 | single target |
| rasa | 1 | Native | 0.54230 | +0.00000 | single target |
| rasa | 1 | Hybrid + ordered BF16 | 0.54293 | +0.00063 | single target |
| rasa | 1 | Hybrid + ordered BF16 + compiled loss | 0.54028 | -0.00202 | single target |
| rmsd | 4 | Native | 1.01833 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Hybrid + ordered BF16 | 1.02180 | +0.00347 | -0.00198, +0.01192 |
| rmsd | 4 | Hybrid + ordered BF16 + compiled loss | 1.01326 | -0.00507 | -0.01397, +0.00052 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 126472 | 489.3 | 95.9 | 65.0 | 76.84 | 1980 | 2619 | 69 | 0.0 | 1.5 |
| native-1 | timed | 120972 | 495.3 | 96.9 | 67.1 | 79.04 | 1980 | 2619 | 70 | 0.0 | 0.6 |
| turbo-1 | warmup | 42852 | 462.5 | 88.4 | 51.6 | 47.58 | 1980 | 2619 | 71 | 0.1 | 6.3 |
| turbo-1 | timed | 40997 | 474.6 | 90.5 | 53.4 | 56.28 | 1980 | 2619 | 72 | 0.0 | 1.4 |
| candidate-1 | warmup | 44075 | 399.4 | 66.6 | 39.4 | 44.45 | 1980 | 2619 | 69 | 0.0 | 2.1 |
| candidate-1 | timed | 39660 | 487.1 | 89.4 | 53.4 | 50.30 | 1980 | 2619 | 71 | 0.0 | 2.4 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 120972 | 96.9 | 7.7 | 151.4 | 0.05 | 0.20 |
| turbo-1 | 0 | 40997 | 90.5 | 9.8 | 154.4 | 0.13 | 0.21 |
| candidate-1 | 0 | 39660 | 89.4 | 10.1 | 158.0 | 0.01 | 0.14 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -67.22% | +205.02% |
| Hybrid + ordered BF16 | -3.26% | +3.37% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)

turbo-1 · timed thermal slowdown ranks none · software power cap ranks 3, 4.

candidate-1 · timed thermal slowdown ranks none · software power cap ranks 3.
