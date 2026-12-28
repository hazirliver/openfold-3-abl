# OpenFold3 · 384 tokens · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. The native repeat uses identical code, settings and parent checkpoint. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.7282 | 1.0000× | 355.3 | 24.18 | 0 | 1.076 |
| Triton | 1 | 7.1933 | 1.0744× | 381.7 | 24.18 | 0.059171 | 1.099 |
| cuEq | 1 | 6.9355 | 1.1143× | 395.9 | 24.20 | 0.089143 | 1.103 |
| Native repeat | 1 | 7.7648 | 0.9953× | 353.6 | 24.18 | 0.036983 | 1.16 |

![Loss](loss.svg)

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94727 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94436 | -0.00291 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94603 | -0.00124 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94537 | -0.00189 | single target |
| gdt_ts | 4 | Native | 0.91471 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91348 | -0.00123 | -0.00271, +0.00025 |
| gdt_ts | 4 | cuEq | 0.91432 | -0.00038 | -0.00148, +0.00034 |
| gdt_ts | 4 | Native repeat | 0.91488 | +0.00017 | -0.00183, +0.00318 |
| lddt_inter_protein_ligand | 1 | Native | 0.85681 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86786 | +0.01105 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86494 | +0.00813 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86659 | +0.00977 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95643 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94924 | -0.00719 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94945 | -0.00698 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.95094 | -0.00549 | single target |
| lddt_intra_complex | 3 | Native | 0.94501 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94490 | -0.00010 | -0.00038, +0.00029 |
| lddt_intra_complex | 3 | cuEq | 0.94450 | -0.00051 | -0.00138, +0.00016 |
| lddt_intra_complex | 3 | Native repeat | 0.94466 | -0.00035 | -0.00122, +0.00022 |
| lddt_intra_dna | 1 | Native | 0.76643 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76711 | +0.00067 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76662 | +0.00019 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76444 | -0.00199 | single target |
| lddt_intra_protein | 1 | Native | 0.98385 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98358 | -0.00027 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98274 | -0.00111 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98276 | -0.00109 | single target |
| lddt_intra_rna | 1 | Native | 0.95631 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95668 | +0.00037 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95564 | -0.00067 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95858 | +0.00227 | single target |
| rasa | 1 | Native | 0.54260 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54099 | -0.00161 | single target |
| rasa | 1 | cuEq | 0.54087 | -0.00173 | single target |
| rasa | 1 | Native repeat | 0.54105 | -0.00156 | single target |
| rmsd | 4 | Native | 1.01701 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.02664 | +0.00963 | +0.00074, +0.01947 |
| rmsd | 4 | cuEq | 1.01564 | -0.00137 | -0.00791, +0.00307 |
| rmsd | 4 | Native repeat | 1.01382 | -0.00319 | -0.03249, +0.01749 |
