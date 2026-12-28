# OpenFold3 · 640 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 19.4648 | 1.0000× | 205.5 | 47.23 | 0 | 1.075 |
| Triton | 1 | 13.3814 | 1.4546× | 298.9 | 43.10 | 0.049072 | 1.021 |
| cuEq | 1 | 10.1745 | 1.9131× | 393.1 | 43.15 | 0.06705 | 1.012 |
| TPF attention | 1 | 12.4856 | 1.5590× | 320.3 | 47.23 | 0.069362 | 1.05 |
| TPF multiply | 1 | 15.9023 | 1.2240× | 251.5 | 47.23 | 0.054654 | 1.021 |
| TPF both | 1 | 10.0351 | 1.9397× | 398.5 | 47.23 | 0.066528 | 1.042 |
| Native repeat | 1 | 19.4892 | 0.9987× | 205.2 | 47.23 | 0.03971 | 1.02 |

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
| dockq_protein_protein_w | 1 | Native | 0.94828 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.91664 | -0.03164 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94486 | -0.00342 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94739 | -0.00089 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94656 | -0.00172 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94608 | -0.00220 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94573 | -0.00255 | single target |
| gdt_ts | 4 | Native | 0.91390 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91431 | +0.00040 | -0.00092, +0.00236 |
| gdt_ts | 4 | cuEq | 0.91506 | +0.00116 | -0.00049, +0.00396 |
| gdt_ts | 4 | TPF attention | 0.91578 | +0.00187 | +0.00020, +0.00397 |
| gdt_ts | 4 | TPF multiply | 0.91350 | -0.00040 | -0.00093, +0.00014 |
| gdt_ts | 4 | TPF both | 0.91488 | +0.00098 | +0.00024, +0.00194 |
| gdt_ts | 4 | Native repeat | 0.91449 | +0.00059 | -0.00016, +0.00174 |
| lddt_inter_protein_ligand | 1 | Native | 0.85412 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.85714 | +0.00303 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86338 | +0.00927 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.87012 | +0.01600 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.85708 | +0.00296 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86129 | +0.00717 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86370 | +0.00959 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94846 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94966 | +0.00120 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94782 | -0.00064 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94916 | +0.00070 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94783 | -0.00063 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.95025 | +0.00179 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.94875 | +0.00029 | single target |
| lddt_intra_complex | 3 | Native | 0.94410 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94460 | +0.00050 | -0.00064, +0.00185 |
| lddt_intra_complex | 3 | cuEq | 0.94462 | +0.00052 | -0.00013, +0.00150 |
| lddt_intra_complex | 3 | TPF attention | 0.94461 | +0.00051 | -0.00045, +0.00140 |
| lddt_intra_complex | 3 | TPF multiply | 0.94372 | -0.00038 | -0.00092, +0.00014 |
| lddt_intra_complex | 3 | TPF both | 0.94507 | +0.00097 | -0.00080, +0.00349 |
| lddt_intra_complex | 3 | Native repeat | 0.94478 | +0.00067 | -0.00072, +0.00225 |
| lddt_intra_dna | 1 | Native | 0.76560 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76582 | +0.00021 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76698 | +0.00138 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76643 | +0.00082 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76600 | +0.00040 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76630 | +0.00070 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76657 | +0.00097 | single target |
| lddt_intra_protein | 1 | Native | 0.98063 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98249 | +0.00186 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98207 | +0.00144 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98170 | +0.00107 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98008 | -0.00055 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98412 | +0.00349 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98276 | +0.00213 | single target |
| lddt_intra_rna | 1 | Native | 0.95510 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95688 | +0.00178 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95664 | +0.00155 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95764 | +0.00254 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95648 | +0.00138 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95664 | +0.00154 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95726 | +0.00216 | single target |
| rasa | 1 | Native | 0.54230 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54123 | -0.00107 | single target |
| rasa | 1 | cuEq | 0.53929 | -0.00300 | single target |
| rasa | 1 | TPF attention | 0.54144 | -0.00086 | single target |
| rasa | 1 | TPF multiply | 0.54492 | +0.00262 | single target |
| rasa | 1 | TPF both | 0.54058 | -0.00171 | single target |
| rasa | 1 | Native repeat | 0.53953 | -0.00277 | single target |
| rmsd | 4 | Native | 1.02343 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01994 | -0.00349 | -0.00927, +0.00236 |
| rmsd | 4 | cuEq | 1.01812 | -0.00532 | -0.01268, +0.00205 |
| rmsd | 4 | TPF attention | 1.00908 | -0.01435 | -0.03607, -0.00201 |
| rmsd | 4 | TPF multiply | 1.02233 | -0.00110 | -0.01769, +0.00958 |
| rmsd | 4 | TPF both | 1.01398 | -0.00945 | -0.02546, +0.00147 |
| rmsd | 4 | Native repeat | 1.01912 | -0.00431 | -0.01111, +0.00116 |
