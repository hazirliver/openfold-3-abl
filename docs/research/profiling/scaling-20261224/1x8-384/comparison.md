# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.9448 | 1.0000× | 345.6 | 24.18 | 0 | 1.084 |
| Triton | 1 | 7.3947 | 1.0744× | 371.4 | 24.18 | 0.027766 | 1.14 |
| cuEq | 1 | 7.1438 | 1.1121× | 384.4 | 24.20 | 0.061699 | 1.11 |
| TPF attention | 1 | 7.3454 | 1.0816× | 373.8 | 24.18 | 0.024007 | 1.105 |
| TPF multiply | 1 | 7.5843 | 1.0475× | 362.1 | 24.18 | 0.033159 | 1.117 |
| TPF both | 1 | 7.1612 | 1.1094× | 383.5 | 24.18 | 0.037631 | 1.082 |
| Native repeat | 1 | 7.9433 | 1.0002× | 345.7 | 24.18 | 0.034074 | 1.107 |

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
| dockq_protein_protein_w | 1 | Native | 0.94453 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94443 | -0.00010 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94494 | +0.00042 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94701 | +0.00248 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94694 | +0.00241 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94499 | +0.00046 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94468 | +0.00015 | single target |
| gdt_ts | 4 | Native | 0.91457 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91561 | +0.00104 | -0.00248, +0.00391 |
| gdt_ts | 4 | cuEq | 0.91515 | +0.00059 | -0.00015, +0.00182 |
| gdt_ts | 4 | TPF attention | 0.91551 | +0.00094 | -0.00002, +0.00197 |
| gdt_ts | 4 | TPF multiply | 0.91596 | +0.00139 | -0.00023, +0.00302 |
| gdt_ts | 4 | TPF both | 0.91455 | -0.00001 | -0.00223, +0.00201 |
| gdt_ts | 4 | Native repeat | 0.91482 | +0.00025 | -0.00007, +0.00063 |
| lddt_inter_protein_ligand | 1 | Native | 0.86761 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86794 | +0.00033 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86459 | -0.00302 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.86742 | -0.00019 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86852 | +0.00091 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86505 | -0.00256 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.87241 | +0.00480 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95095 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.95114 | +0.00019 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94848 | -0.00247 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94964 | -0.00131 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94832 | -0.00263 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94966 | -0.00129 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.94752 | -0.00343 | single target |
| lddt_intra_complex | 3 | Native | 0.94528 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94510 | -0.00018 | -0.00145, +0.00087 |
| lddt_intra_complex | 3 | cuEq | 0.94460 | -0.00068 | -0.00142, -0.00001 |
| lddt_intra_complex | 3 | TPF attention | 0.94440 | -0.00087 | -0.00181, +0.00035 |
| lddt_intra_complex | 3 | TPF multiply | 0.94392 | -0.00135 | -0.00301, +0.00019 |
| lddt_intra_complex | 3 | TPF both | 0.94470 | -0.00057 | -0.00132, -0.00014 |
| lddt_intra_complex | 3 | Native repeat | 0.94549 | +0.00021 | -0.00006, +0.00073 |
| lddt_intra_dna | 1 | Native | 0.76748 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76680 | -0.00068 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76554 | -0.00194 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76489 | -0.00259 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76543 | -0.00205 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76654 | -0.00094 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76857 | +0.00109 | single target |
| lddt_intra_protein | 1 | Native | 0.98337 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98438 | +0.00101 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98294 | -0.00042 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98259 | -0.00077 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98050 | -0.00287 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98359 | +0.00023 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98426 | +0.00089 | single target |
| lddt_intra_rna | 1 | Native | 0.95869 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95641 | -0.00228 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95625 | -0.00244 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95689 | -0.00179 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95640 | -0.00228 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95594 | -0.00275 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95852 | -0.00017 | single target |
| rasa | 1 | Native | 0.54203 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54292 | +0.00089 | single target |
| rasa | 1 | cuEq | 0.54276 | +0.00073 | single target |
| rasa | 1 | TPF attention | 0.54239 | +0.00036 | single target |
| rasa | 1 | TPF multiply | 0.54002 | -0.00201 | single target |
| rasa | 1 | TPF both | 0.54009 | -0.00194 | single target |
| rasa | 1 | Native repeat | 0.54172 | -0.00031 | single target |
| rmsd | 4 | Native | 1.02011 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01112 | -0.00899 | -0.02561, +0.01178 |
| rmsd | 4 | cuEq | 1.01737 | -0.00274 | -0.01560, +0.00561 |
| rmsd | 4 | TPF attention | 1.01584 | -0.00427 | -0.01771, +0.00466 |
| rmsd | 4 | TPF multiply | 1.01296 | -0.00715 | -0.02272, +0.00842 |
| rmsd | 4 | TPF both | 1.02203 | +0.00191 | -0.01300, +0.01174 |
| rmsd | 4 | Native repeat | 1.01338 | -0.00674 | -0.01315, -0.00033 |
