# OpenFold3 · 640 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 20.1371 | 1.0000× | 398.3 | 47.23 | 0 | 0.9453 |
| Triton | 1 | 13.8825 | 1.4505× | 577.7 | 46.69 | 0.0081953 | 0.9418 |
| cuEq | 1 | 10.9555 | 1.8381× | 732.0 | 46.74 | 0.012241 | 1.022 |
| TPF attention | 1 | 13.0326 | 1.5451× | 615.4 | 47.23 | 0.014019 | 0.9232 |
| TPF multiply | 1 | 16.4874 | 1.2214× | 486.4 | 47.23 | 0.017667 | 0.9565 |
| TPF both | 1 | 10.8171 | 1.8616× | 741.4 | 47.23 | 0.012352 | 0.9478 |
| Native repeat | 1 | 20.1496 | 0.9994× | 398.0 | 47.23 | 0.014458 | 0.9501 |

![Loss](loss.svg)

## TurboPairFormer dispatch

Runtime 8399 · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.

| Arm | Round | Attention | Multiplication |
|---|---:|---:|---:|
| Native | 1 | 0 / 0 | 0 / 0 |
| Triton | 1 | 0 / 0 | 0 / 0 |
| cuEq | 1 | 0 / 0 | 0 / 0 |
| TPF attention | 1 | 600 / 16 | 0 / 0 |
| TPF multiply | 1 | 0 / 0 | 600 / 16 |
| TPF both | 1 | 600 / 16 | 600 / 16 |
| Native repeat | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94549 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94484 | -0.00065 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94462 | -0.00086 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94610 | +0.00061 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94648 | +0.00099 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94543 | -0.00005 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.91621 | -0.02928 | single target |
| gdt_ts | 4 | Native | 0.91258 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91415 | +0.00157 | +0.00029, +0.00384 |
| gdt_ts | 4 | cuEq | 0.91423 | +0.00164 | +0.00025, +0.00404 |
| gdt_ts | 4 | TPF attention | 0.91496 | +0.00238 | +0.00029, +0.00624 |
| gdt_ts | 4 | TPF multiply | 0.91477 | +0.00219 | +0.00047, +0.00386 |
| gdt_ts | 4 | TPF both | 0.91606 | +0.00347 | +0.00039, +0.00656 |
| gdt_ts | 4 | Native repeat | 0.91444 | +0.00186 | +0.00023, +0.00433 |
| lddt_inter_protein_ligand | 1 | Native | 0.86444 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86764 | +0.00319 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86294 | -0.00150 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.86736 | +0.00292 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86176 | -0.00268 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.85472 | -0.00973 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86808 | +0.00364 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94672 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94918 | +0.00246 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94723 | +0.00051 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94790 | +0.00119 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.95162 | +0.00491 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94754 | +0.00082 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.95358 | +0.00686 | single target |
| lddt_intra_complex | 3 | Native | 0.94437 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94494 | +0.00057 | +0.00003, +0.00155 |
| lddt_intra_complex | 3 | cuEq | 0.94463 | +0.00025 | -0.00012, +0.00064 |
| lddt_intra_complex | 3 | TPF attention | 0.94494 | +0.00056 | +0.00011, +0.00089 |
| lddt_intra_complex | 3 | TPF multiply | 0.94530 | +0.00093 | +0.00006, +0.00146 |
| lddt_intra_complex | 3 | TPF both | 0.94476 | +0.00039 | +0.00027, +0.00055 |
| lddt_intra_complex | 3 | Native repeat | 0.94484 | +0.00047 | -0.00001, +0.00108 |
| lddt_intra_dna | 1 | Native | 0.76625 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76670 | +0.00045 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76735 | +0.00110 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76867 | +0.00242 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76727 | +0.00102 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76760 | +0.00136 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76570 | -0.00055 | single target |
| lddt_intra_protein | 1 | Native | 0.98215 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98367 | +0.00152 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98278 | +0.00063 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98294 | +0.00079 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98357 | +0.00142 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98272 | +0.00056 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98334 | +0.00119 | single target |
| lddt_intra_rna | 1 | Native | 0.95777 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95794 | +0.00017 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95797 | +0.00020 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95793 | +0.00016 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95826 | +0.00049 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95835 | +0.00058 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95829 | +0.00052 | single target |
| rasa | 1 | Native | 0.54126 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54190 | +0.00064 | single target |
| rasa | 1 | cuEq | 0.54514 | +0.00388 | single target |
| rasa | 1 | TPF attention | 0.54268 | +0.00142 | single target |
| rasa | 1 | TPF multiply | 0.54646 | +0.00520 | single target |
| rasa | 1 | TPF both | 0.54584 | +0.00458 | single target |
| rasa | 1 | Native repeat | 0.54157 | +0.00032 | single target |
| rmsd | 4 | Native | 1.03018 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01070 | -0.01948 | -0.04633, -0.00320 |
| rmsd | 4 | cuEq | 1.01711 | -0.01306 | -0.02860, -0.00256 |
| rmsd | 4 | TPF attention | 1.02040 | -0.00978 | -0.02026, +0.00009 |
| rmsd | 4 | TPF multiply | 1.01658 | -0.01360 | -0.03056, -0.00251 |
| rmsd | 4 | TPF both | 1.00784 | -0.02233 | -0.04394, -0.00506 |
| rmsd | 4 | Native repeat | 1.01436 | -0.01581 | -0.04340, +0.00102 |
