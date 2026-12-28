# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.3823 | 1.0000× | 655.6 | 25.08 | 0 | 1.021 |
| Triton | 1 | 7.9531 | 1.0540× | 691.0 | 25.08 | 0.01626 | 1.032 |
| cuEq | 1 | 7.7206 | 1.0857× | 711.8 | 25.10 | 0.030128 | 1.148 |
| TPF attention | 1 | 7.8941 | 1.0618× | 696.2 | 25.08 | 0.024727 | 1.055 |
| TPF multiply | 1 | 8.1003 | 1.0348× | 678.4 | 25.08 | 0.017294 | 1.033 |
| TPF both | 1 | 7.6687 | 1.0930× | 716.6 | 25.08 | 0.029844 | 1.042 |
| Native repeat | 1 | 8.4003 | 0.9979× | 654.2 | 25.08 | 0.032308 | 1.03 |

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
| dockq_protein_protein_w | 1 | Native | 0.94514 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94602 | +0.00089 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94584 | +0.00070 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94594 | +0.00080 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94608 | +0.00094 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94572 | +0.00058 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94634 | +0.00120 | single target |
| gdt_ts | 4 | Native | 0.91732 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91435 | -0.00297 | -0.00526, -0.00099 |
| gdt_ts | 4 | cuEq | 0.91399 | -0.00333 | -0.00528, -0.00137 |
| gdt_ts | 4 | TPF attention | 0.91491 | -0.00241 | -0.00513, -0.00033 |
| gdt_ts | 4 | TPF multiply | 0.91521 | -0.00210 | -0.00355, -0.00066 |
| gdt_ts | 4 | TPF both | 0.91603 | -0.00128 | -0.00212, -0.00058 |
| gdt_ts | 4 | Native repeat | 0.91395 | -0.00337 | -0.00564, -0.00136 |
| lddt_inter_protein_ligand | 1 | Native | 0.86272 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86364 | +0.00091 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86643 | +0.00370 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.85900 | -0.00372 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.85133 | -0.01140 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.85021 | -0.01251 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86866 | +0.00594 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94977 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94842 | -0.00135 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95038 | +0.00061 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94896 | -0.00081 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.95150 | +0.00173 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94865 | -0.00112 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.94930 | -0.00047 | single target |
| lddt_intra_complex | 3 | Native | 0.94542 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94453 | -0.00089 | -0.00109, -0.00066 |
| lddt_intra_complex | 3 | cuEq | 0.94490 | -0.00052 | -0.00122, +0.00011 |
| lddt_intra_complex | 3 | TPF attention | 0.94504 | -0.00038 | -0.00071, +0.00016 |
| lddt_intra_complex | 3 | TPF multiply | 0.94532 | -0.00010 | -0.00049, +0.00030 |
| lddt_intra_complex | 3 | TPF both | 0.94459 | -0.00083 | -0.00094, -0.00071 |
| lddt_intra_complex | 3 | Native repeat | 0.94448 | -0.00095 | -0.00165, -0.00043 |
| lddt_intra_dna | 1 | Native | 0.76672 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76306 | -0.00366 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76340 | -0.00333 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76437 | -0.00235 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76492 | -0.00180 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76490 | -0.00182 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76561 | -0.00112 | single target |
| lddt_intra_protein | 1 | Native | 0.98327 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98276 | -0.00051 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98364 | +0.00038 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98282 | -0.00045 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98289 | -0.00038 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98259 | -0.00068 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98192 | -0.00135 | single target |
| lddt_intra_rna | 1 | Native | 0.95885 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95902 | +0.00017 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95836 | -0.00049 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95919 | +0.00034 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95956 | +0.00071 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95866 | -0.00019 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95945 | +0.00060 | single target |
| rasa | 1 | Native | 0.54451 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54377 | -0.00074 | single target |
| rasa | 1 | cuEq | 0.54111 | -0.00340 | single target |
| rasa | 1 | TPF attention | 0.54004 | -0.00447 | single target |
| rasa | 1 | TPF multiply | 0.54184 | -0.00266 | single target |
| rasa | 1 | TPF both | 0.54426 | -0.00025 | single target |
| rasa | 1 | Native repeat | 0.53634 | -0.00817 | single target |
| rmsd | 4 | Native | 1.00522 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01027 | +0.00505 | -0.00227, +0.01609 |
| rmsd | 4 | cuEq | 1.01461 | +0.00939 | +0.00340, +0.01541 |
| rmsd | 4 | TPF attention | 1.00732 | +0.00210 | -0.00559, +0.01290 |
| rmsd | 4 | TPF multiply | 1.01288 | +0.00766 | +0.00119, +0.01605 |
| rmsd | 4 | TPF both | 1.00847 | +0.00325 | -0.00216, +0.00966 |
| rmsd | 4 | Native repeat | 1.02178 | +0.01656 | +0.00379, +0.03575 |
