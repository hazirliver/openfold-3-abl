# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses cueq dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory. All arms use ordered prefetch depth 8 verified on every rank. All arms use the same bounded archive reader.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +45.48% | +0.123 | -0.00103 |
| cuEq | +4.95% | +0.105 | +0.00035 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 6.8605 | 1.0000× | 801.0 | 25.08 | 0 | 1.233 |
| cuEq | 1 | 4.9494 | 1.3861× | 1110.3 | 25.10 | 0.033283 | 1.073 |
| graph-loop | 1 | 4.7159 | 1.4548× | 1165.3 | 25.21 | 0.019112 | 1.073 |

## Candidate evidence

Candidate graph-loop · 3 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/structure/diffusion_module.py`
Changed file `openfold3/core/utils/exponential_moving_average.py`
Changed file `openfold3/core/utils/grad_manager.py`

First-batch calls to openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale on rank zero by round were [1].

First-batch calls to openfold3.core.model.structure.diffusion_module:_TokenReplay.run on rank zero by round were [20].

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| graph-loop | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94586 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94577 | -0.00009 | single target |
| dockq_protein_protein_w | 1 | graph-loop | 0.94527 | -0.00059 | single target |
| gdt_ts | 4 | Native | 0.91471 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | cuEq | 0.91591 | +0.00120 | -0.00072, +0.00340 |
| gdt_ts | 4 | graph-loop | 0.91515 | +0.00043 | +0.00002, +0.00090 |
| lddt_inter_protein_ligand | 1 | Native | 0.87282 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86224 | -0.01058 | single target |
| lddt_inter_protein_ligand | 1 | graph-loop | 0.86779 | -0.00503 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95048 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94888 | -0.00160 | single target |
| lddt_inter_protein_protein | 1 | graph-loop | 0.94880 | -0.00168 | single target |
| lddt_intra_complex | 3 | Native | 0.94533 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | cuEq | 0.94517 | -0.00016 | -0.00110, +0.00128 |
| lddt_intra_complex | 3 | graph-loop | 0.94491 | -0.00042 | -0.00168, +0.00117 |
| lddt_intra_dna | 1 | Native | 0.76480 | +0.00000 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76615 | +0.00135 | single target |
| lddt_intra_dna | 1 | graph-loop | 0.76626 | +0.00145 | single target |
| lddt_intra_protein | 1 | Native | 0.98328 | +0.00000 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98257 | -0.00072 | single target |
| lddt_intra_protein | 1 | graph-loop | 0.98259 | -0.00070 | single target |
| lddt_intra_rna | 1 | Native | 0.95837 | +0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95941 | +0.00104 | single target |
| lddt_intra_rna | 1 | graph-loop | 0.95954 | +0.00117 | single target |
| rasa | 1 | Native | 0.54117 | +0.00000 | single target |
| rasa | 1 | cuEq | 0.54317 | +0.00199 | single target |
| rasa | 1 | graph-loop | 0.54030 | -0.00087 | single target |
| rmsd | 4 | Native | 1.00775 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | cuEq | 1.00986 | +0.00212 | -0.01116, +0.01900 |
| rmsd | 4 | graph-loop | 1.01101 | +0.00326 | +0.00054, +0.00572 |

## Energy and utilization

NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.

![Infrastructure](infrastructure.svg)

| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native-1 | warmup | 47779 | 377.4 | 83.5 | 43.3 | 24.09 | 1980 | 2619 | 67 | 0.0 | 16.8 |
| native-1 | timed | 44721 | 412.7 | 85.6 | 46.6 | 26.47 | 1980 | 2619 | 67 | 0.0 | 4.2 |
| cueq-1 | warmup | 29581 | 291.4 | 66.4 | 25.1 | 22.35 | 1980 | 2619 | 64 | 0.0 | 11.1 |
| cueq-1 | timed | 26530 | 337.5 | 75.5 | 31.9 | 26.40 | 1980 | 2619 | 65 | 0.0 | 5.3 |
| candidate-1 | warmup | 28812 | 296.7 | 69.1 | 26.5 | 22.45 | 1980 | 2619 | 66 | 0.0 | 14.9 |
| candidate-1 | timed | 26113 | 344.0 | 82.7 | 35.4 | 26.63 | 1980 | 2619 | 66 | 0.0 | 10.6 |

| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-1 | 0 | 22131 | 84.9 | 9.8 | 148.2 | 0.00 | 0.16 |
| native-1 | 1 | 22591 | 86.3 | 9.9 | 148.2 | 0.00 | 0.14 |
| cueq-1 | 0 | 13079 | 74.5 | 11.1 | 149.7 | 0.01 | 0.15 |
| cueq-1 | 1 | 13451 | 76.5 | 11.3 | 149.9 | 0.03 | 0.14 |
| candidate-1 | 0 | 12884 | 84.0 | 11.4 | 150.1 | 0.29 | 0.30 |
| candidate-1 | 1 | 13229 | 81.3 | 11.6 | 149.8 | 0.30 | 0.29 |

## Candidate energy comparison

GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.

| Compared with | J/update change | Tokens/J change |
|---|---:|---:|
| Native | -41.61% | +71.26% |
| cuEq | -1.57% | +1.59% |

## Changes over training

Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.

![Training timeline](telemetry.svg)
