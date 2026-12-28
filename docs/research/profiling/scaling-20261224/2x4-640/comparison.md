# OpenFold3 · 640 tokens · 2×4 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 19.4296 | 1.0000× | 205.8 | 47.23 | 0 | 1.088 |
| Triton | 1 | 13.2893 | 1.4620× | 300.9 | 43.10 | 0.04631 | 1.015 |
| cuEq | 1 | 9.9846 | 1.9459× | 400.5 | 43.15 | 0.074761 | 1.059 |
| TPF attention | 1 | 12.3811 | 1.5693× | 323.0 | 47.23 | 0.064246 | 1.004 |
| TPF multiply | 1 | 15.8249 | 1.2278× | 252.7 | 47.23 | 0.031558 | 1.107 |
| TPF both | 1 | 9.8505 | 1.9724× | 406.0 | 47.23 | 0.02451 | 1.02 |
| Native repeat | 1 | 19.4266 | 1.0002× | 205.9 | 47.23 | 0.062938 | 1.014 |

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
| dockq_protein_protein_w | 1 | Native | 0.91554 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94616 | +0.03062 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.91761 | +0.00207 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94567 | +0.03013 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94646 | +0.03092 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.91614 | +0.00060 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94509 | +0.02955 | single target |
| gdt_ts | 4 | Native | 0.91402 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91531 | +0.00129 | -0.00060, +0.00450 |
| gdt_ts | 4 | cuEq | 0.91516 | +0.00114 | -0.00018, +0.00254 |
| gdt_ts | 4 | TPF attention | 0.91542 | +0.00141 | +0.00020, +0.00261 |
| gdt_ts | 4 | TPF multiply | 0.91308 | -0.00094 | -0.00178, -0.00025 |
| gdt_ts | 4 | TPF both | 0.91349 | -0.00053 | -0.00158, +0.00052 |
| gdt_ts | 4 | Native repeat | 0.91571 | +0.00169 | -0.00005, +0.00490 |
| lddt_inter_protein_ligand | 1 | Native | 0.85805 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86110 | +0.00304 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86330 | +0.00524 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.85479 | -0.00327 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.85695 | -0.00110 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.85483 | -0.00323 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86950 | +0.01145 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94817 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.95248 | +0.00431 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95308 | +0.00491 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94853 | +0.00036 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94908 | +0.00091 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95365 | +0.00548 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.94750 | -0.00067 | single target |
| lddt_intra_complex | 3 | Native | 0.94449 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94467 | +0.00018 | -0.00065, +0.00143 |
| lddt_intra_complex | 3 | cuEq | 0.94428 | -0.00021 | -0.00114, +0.00074 |
| lddt_intra_complex | 3 | TPF attention | 0.94536 | +0.00087 | -0.00039, +0.00236 |
| lddt_intra_complex | 3 | TPF multiply | 0.94453 | +0.00003 | -0.00024, +0.00018 |
| lddt_intra_complex | 3 | TPF both | 0.94451 | +0.00002 | -0.00034, +0.00031 |
| lddt_intra_complex | 3 | Native repeat | 0.94481 | +0.00032 | -0.00022, +0.00061 |
| lddt_intra_dna | 1 | Native | 0.76559 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76600 | +0.00041 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76577 | +0.00018 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76791 | +0.00232 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76698 | +0.00139 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76482 | -0.00077 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76536 | -0.00023 | single target |
| lddt_intra_protein | 1 | Native | 0.98247 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98180 | -0.00067 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98085 | -0.00161 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98314 | +0.00067 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98268 | +0.00022 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98220 | -0.00027 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98304 | +0.00058 | single target |
| lddt_intra_rna | 1 | Native | 0.95739 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95647 | -0.00092 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95689 | -0.00050 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95617 | -0.00122 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95670 | -0.00070 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95714 | -0.00025 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95685 | -0.00054 | single target |
| rasa | 1 | Native | 0.54243 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54309 | +0.00066 | single target |
| rasa | 1 | cuEq | 0.53894 | -0.00349 | single target |
| rasa | 1 | TPF attention | 0.54668 | +0.00425 | single target |
| rasa | 1 | TPF multiply | 0.54122 | -0.00121 | single target |
| rasa | 1 | TPF both | 0.54332 | +0.00088 | single target |
| rasa | 1 | Native repeat | 0.54087 | -0.00157 | single target |
| rmsd | 4 | Native | 1.02617 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.00594 | -0.02023 | -0.05857, +0.00121 |
| rmsd | 4 | cuEq | 1.01331 | -0.01286 | -0.03286, -0.00014 |
| rmsd | 4 | TPF attention | 1.01356 | -0.01261 | -0.02363, -0.00160 |
| rmsd | 4 | TPF multiply | 1.02931 | +0.00314 | -0.00118, +0.00866 |
| rmsd | 4 | TPF both | 1.02320 | -0.00297 | -0.00798, +0.00114 |
| rmsd | 4 | Native repeat | 1.01287 | -0.01330 | -0.03675, -0.00029 |
