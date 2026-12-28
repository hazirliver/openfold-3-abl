# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +36.11% | +0.123 | +0.00028 |
| cuEq | +1.10% | +0.105 | -0.00084 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8327 | 1.0000× | 401.9 | 24.18 | 0 | 1.083 |
| cuEq | 1 | 5.0748 | 1.3464× | 541.1 | 24.20 | 0.082288 | 1.278 |
| rollout-graph | 1 | 5.0198 | 1.3611× | 547.0 | 24.30 | 0.044133 | 1.085 |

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

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94502 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.91729 | -0.02773 | single target |
| dockq_protein_protein_w | 1 | rollout-graph | 0.94551 | +0.00049 | single target |
| gdt_ts | 4 | Native | 0.91283 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91361 | +0.00078 | -0.00258, +0.00593 |
| gdt_ts | 4 | rollout-graph | 0.91159 | -0.00124 | -0.00186, -0.00060 |
| lddt_inter_protein_ligand | 1 | Native | 0.85711 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.87001 | +0.01290 | single target |
| lddt_inter_protein_ligand | 1 | rollout-graph | 0.85707 | -0.00004 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94744 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94647 | -0.00097 | single target |
| lddt_inter_protein_protein | 1 | rollout-graph | 0.94802 | +0.00059 | single target |
| lddt_intra_complex | 3 | Native | 0.94497 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94406 | -0.00091 | -0.00235, +0.00012 |
| lddt_intra_complex | 3 | rollout-graph | 0.94447 | -0.00050 | -0.00076, -0.00020 |
| lddt_intra_dna | 1 | Native | 0.76656 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76453 | -0.00203 | single target |
| lddt_intra_dna | 1 | rollout-graph | 0.76713 | +0.00057 | single target |
| lddt_intra_protein | 1 | Native | 0.98344 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98117 | -0.00226 | single target |
| lddt_intra_protein | 1 | rollout-graph | 0.98270 | -0.00074 | single target |
| lddt_intra_rna | 1 | Native | 0.95651 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95893 | +0.00242 | single target |
| lddt_intra_rna | 1 | rollout-graph | 0.95632 | -0.00019 | single target |
| rasa | 1 | Native | 0.54240 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54187 | -0.00053 | single target |
| rasa | 1 | rollout-graph | 0.54510 | +0.00270 | single target |
| rmsd | 4 | Native | 1.03165 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.02138 | -0.01027 | -0.05499, +0.01803 |
| rmsd | 4 | rollout-graph | 1.03856 | +0.00691 | +0.00288, +0.01130 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 23851 | 401.5 | 83.9 | 45.8 | 24.24 | 1980 | 2619 | 66 | 0.0 | 5.1 |
| native-1 | timed | 22707 | 414.7 | 84.8 | 48.6 | 26.31 | 1980 | 2619 | 67 | 0.0 | 3.1 |
| cueq-1 | warmup | 14471 | 319.1 | 64.9 | 27.8 | 22.18 | 1980 | 2619 | 64 | 0.0 | 7.9 |
| cueq-1 | timed | 13675 | 337.0 | 74.1 | 31.8 | 26.13 | 1980 | 2619 | 65 | 0.0 | 4.5 |
| candidate-1 | warmup | 14231 | 314.3 | 66.2 | 30.6 | 22.38 | 1980 | 2619 | 64 | 0.0 | 4.8 |
| candidate-1 | timed | 13618 | 341.5 | 77.8 | 29.9 | 26.42 | 1980 | 2619 | 65 | 0.0 | 6.8 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22707 | 84.8 | 10.3 | 150.4 | 0.01 | 0.14 |
| cueq-1 | 0 | 13675 | 74.1 | 11.6 | 152.7 | 0.01 | 0.14 |
| candidate-1 | 0 | 13618 | 77.8 | 11.6 | 152.2 | 0.27 | 0.28 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -40.03% | +66.75% |
| cuEq | -0.42% | +0.42% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
