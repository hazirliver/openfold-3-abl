# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +12.95% | +0.123 | +0.00121 |
| cuEq | +1.96% | +0.105 | -0.00162 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.9814 | 1.0000× | 344.1 | 24.18 | 0 | 1.188 |
| cuEq | 1 | 7.2049 | 1.1078× | 381.1 | 24.20 | 0.0781 | 1.121 |
| rollout-graph | 1 | 7.0661 | 1.1295× | 388.6 | 24.30 | 0.092217 | 1.11 |

## Candidate evidence

Candidate rollout-graph · 1 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/structure/diffusion_module.py`

First-batch calls to openfold3.core.model.structure.diffusion_module:_TokenReplay.run on rank zero by round were [20].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| rollout-graph | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95060 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.95064 | +0.00003 | single target |
| dockq_protein_protein_w | 1 | rollout-graph | 0.95079 | +0.00019 | single target |
| gdt_ts | 4 | Native | 0.90695 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91145 | +0.00450 | +0.00023, +0.00877 |
| gdt_ts | 4 | rollout-graph | 0.91110 | +0.00415 | +0.00018, +0.01169 |
| lddt_inter_protein_ligand | 1 | Native | 0.83612 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86717 | +0.03105 | single target |
| lddt_inter_protein_ligand | 1 | rollout-graph | 0.84801 | +0.01189 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94735 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94712 | -0.00023 | single target |
| lddt_inter_protein_protein | 1 | rollout-graph | 0.94623 | -0.00112 | single target |
| lddt_intra_complex | 3 | Native | 0.94203 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94251 | +0.00048 | -0.00046, +0.00109 |
| lddt_intra_complex | 3 | rollout-graph | 0.94236 | +0.00033 | -0.00015, +0.00119 |
| lddt_intra_dna | 1 | Native | 0.77183 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76950 | -0.00233 | single target |
| lddt_intra_dna | 1 | rollout-graph | 0.76897 | -0.00287 | single target |
| lddt_intra_protein | 1 | Native | 0.98139 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98218 | +0.00079 | single target |
| lddt_intra_protein | 1 | rollout-graph | 0.98258 | +0.00119 | single target |
| lddt_intra_rna | 1 | Native | 0.95207 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95110 | -0.00098 | single target |
| lddt_intra_rna | 1 | rollout-graph | 0.95167 | -0.00041 | single target |
| rasa | 1 | Native | 0.56210 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.55506 | -0.00704 | single target |
| rasa | 1 | rollout-graph | 0.56154 | -0.00056 | single target |
| rmsd | 4 | Native | 1.05600 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.03705 | -0.01895 | -0.04691, -0.00068 |
| rmsd | 4 | rollout-graph | 1.03561 | -0.02039 | -0.05762, -0.00026 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 24280 | 396.7 | 84.3 | 42.5 | 24.30 | 1980 | 2619 | 65 | 0.0 | 5.2 |
| native-1 | timed | 23891 | 374.5 | 84.8 | 39.6 | 26.30 | 1980 | 2619 | 66 | 0.0 | 4.7 |
| cueq-1 | warmup | 16084 | 274.6 | 69.9 | 22.8 | 22.61 | 1980 | 2619 | 63 | 0.0 | 12.9 |
| cueq-1 | timed | 15844 | 274.2 | 77.3 | 21.4 | 26.14 | 1980 | 2619 | 64 | 0.0 | 4.7 |
| candidate-1 | warmup | 15978 | 270.5 | 73.3 | 21.1 | 22.80 | 1980 | 2619 | 64 | 0.0 | 12.5 |
| candidate-1 | timed | 15707 | 278.2 | 81.2 | 21.7 | 26.42 | 1980 | 2619 | 64 | 0.0 | 8.9 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 23891 | 84.8 | 9.8 | 148.0 | 0.01 | 0.14 |
| cueq-1 | 0 | 15844 | 77.3 | 9.9 | 148.8 | 0.18 | 0.24 |
| candidate-1 | 0 | 15707 | 81.2 | 9.9 | 148.7 | 0.00 | 0.15 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -34.26% | +52.11% |
| cuEq | -0.86% | +0.87% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
