# OpenFold3 · 384 tokens · 2×4 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.6454 | 1.0000× | 359.2 | 24.18 | 0 | 1.136 |
| Triton | 1 | 7.1167 | 1.0743× | 385.9 | 24.18 | 0.043717 | 1.167 |
| cuEq | 1 | 6.7917 | 1.1257× | 404.3 | 24.20 | 0.057565 | 1.108 |
| TPF attention | 1 | 7.0328 | 1.0871× | 390.5 | 24.18 | 0.071136 | 1.108 |
| TPF multiply | 1 | 7.2763 | 1.0507× | 377.4 | 24.18 | 0.048266 | 1.116 |
| TPF both | 1 | 6.8164 | 1.1216× | 402.9 | 24.18 | 0.10365 | 1.104 |
| Native repeat | 1 | 7.5674 | 1.0103× | 362.9 | 24.18 | 0.030392 | 1.093 |

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Triton | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| TPF attention | 1 | 360 / 16 | 0 / 0 |
| TPF multiply | 1 | 0 / 0 | 360 / 16 |
| TPF both | 1 | 360 / 16 | 360 / 16 |
| Native repeat | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94586 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94306 | -0.00280 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94476 | -0.00110 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94647 | +0.00061 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94644 | +0.00058 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94513 | -0.00073 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94526 | -0.00060 | single target |
| gdt_ts | 4 | Native | 0.91462 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91427 | -0.00035 | -0.00262, +0.00167 |
| gdt_ts | 4 | cuEq | 0.91358 | -0.00103 | -0.00312, +0.00106 |
| gdt_ts | 4 | TPF attention | 0.91514 | +0.00053 | -0.00137, +0.00186 |
| gdt_ts | 4 | TPF multiply | 0.91485 | +0.00023 | -0.00021, +0.00067 |
| gdt_ts | 4 | TPF both | 0.91361 | -0.00101 | -0.00170, +0.00009 |
| gdt_ts | 4 | Native repeat | 0.91420 | -0.00042 | -0.00224, +0.00102 |
| lddt_inter_protein_ligand | 1 | Native | 0.86555 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86448 | -0.00108 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86225 | -0.00330 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.86215 | -0.00341 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86989 | +0.00434 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86458 | -0.00097 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86024 | -0.00531 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95624 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94707 | -0.00918 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95088 | -0.00537 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94712 | -0.00912 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.95249 | -0.00375 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95078 | -0.00547 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.95146 | -0.00478 | single target |
| lddt_intra_complex | 3 | Native | 0.94429 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94485 | +0.00056 | -0.00009, +0.00181 |
| lddt_intra_complex | 3 | cuEq | 0.94531 | +0.00102 | +0.00025, +0.00244 |
| lddt_intra_complex | 3 | TPF attention | 0.94475 | +0.00047 | -0.00012, +0.00122 |
| lddt_intra_complex | 3 | TPF multiply | 0.94500 | +0.00071 | -0.00032, +0.00180 |
| lddt_intra_complex | 3 | TPF both | 0.94437 | +0.00008 | -0.00005, +0.00021 |
| lddt_intra_complex | 3 | Native repeat | 0.94490 | +0.00061 | +0.00008, +0.00157 |
| lddt_intra_dna | 1 | Native | 0.76725 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76527 | -0.00198 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76544 | -0.00181 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76561 | -0.00164 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76851 | +0.00126 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76553 | -0.00172 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76532 | -0.00192 | single target |
| lddt_intra_protein | 1 | Native | 0.98190 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98382 | +0.00193 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98451 | +0.00261 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98330 | +0.00141 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98406 | +0.00217 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98207 | +0.00017 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98375 | +0.00185 | single target |
| lddt_intra_rna | 1 | Native | 0.95651 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95650 | -0.00000 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95938 | +0.00288 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95846 | +0.00196 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95599 | -0.00052 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95918 | +0.00268 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95659 | +0.00009 | single target |
| rasa | 1 | Native | 0.53932 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54101 | +0.00169 | single target |
| rasa | 1 | cuEq | 0.54490 | +0.00557 | single target |
| rasa | 1 | TPF attention | 0.54409 | +0.00477 | single target |
| rasa | 1 | TPF multiply | 0.53845 | -0.00088 | single target |
| rasa | 1 | TPF both | 0.54255 | +0.00323 | single target |
| rasa | 1 | Native repeat | 0.54522 | +0.00590 | single target |
| rmsd | 4 | Native | 1.01620 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.02558 | +0.00938 | -0.00737, +0.03516 |
| rmsd | 4 | cuEq | 1.02691 | +0.01071 | -0.01065, +0.03449 |
| rmsd | 4 | TPF attention | 1.01957 | +0.00337 | -0.00839, +0.01513 |
| rmsd | 4 | TPF multiply | 1.01564 | -0.00056 | -0.00779, +0.00883 |
| rmsd | 4 | TPF both | 1.02705 | +0.01085 | -0.00178, +0.02129 |
| rmsd | 4 | Native repeat | 1.01649 | +0.00029 | -0.00343, +0.00323 |
