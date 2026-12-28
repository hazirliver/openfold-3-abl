# OpenFold3 · 768 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 30.4460 | 1.0000× | 148.0 | 69.12 | 0 | 1.024 |
| Triton | 1 | 20.2458 | 1.5038× | 222.5 | 59.67 | 0.074862 | 1.015 |
| cuEq | 1 | 12.9916 | 2.3435× | 346.8 | 59.74 | 0.023994 | 1.031 |
| TPF attention | 1 | 18.3933 | 1.6553× | 244.9 | 69.12 | 0.046971 | 1.016 |
| TPF multiply | 1 | 24.2435 | 1.2558× | 185.8 | 69.12 | 0.058307 | 1.024 |
| TPF both | 1 | 12.6246 | 2.4116× | 356.9 | 69.12 | 0.050303 | 1.022 |
| Native repeat | 1 | 30.4542 | 0.9997× | 147.9 | 69.12 | 0.04792 | 1.029 |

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
| dockq_protein_protein_w | 1 | Native | 0.94561 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94868 | +0.00307 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.91625 | -0.02936 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.91768 | -0.02793 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94600 | +0.00039 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.91614 | -0.02946 | single target |
| dockq_protein_protein_w | 1 | Native repeat | 0.94553 | -0.00008 | single target |
| gdt_ts | 4 | Native | 0.91583 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91520 | -0.00063 | -0.00127, -0.00000 |
| gdt_ts | 4 | cuEq | 0.91348 | -0.00236 | -0.00493, -0.00005 |
| gdt_ts | 4 | TPF attention | 0.91521 | -0.00063 | -0.00349, +0.00202 |
| gdt_ts | 4 | TPF multiply | 0.91416 | -0.00167 | -0.00290, -0.00054 |
| gdt_ts | 4 | TPF both | 0.91675 | +0.00092 | -0.00047, +0.00341 |
| gdt_ts | 4 | Native repeat | 0.91487 | -0.00097 | -0.00294, +0.00024 |
| lddt_inter_protein_ligand | 1 | Native | 0.85619 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.87099 | +0.01480 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86049 | +0.00430 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.85755 | +0.00136 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86139 | +0.00520 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86795 | +0.01176 | single target |
| lddt_inter_protein_ligand | 1 | Native repeat | 0.86671 | +0.01052 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94839 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94802 | -0.00037 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95257 | +0.00419 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.95326 | +0.00487 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94744 | -0.00095 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94657 | -0.00181 | single target |
| lddt_inter_protein_protein | 1 | Native repeat | 0.94749 | -0.00089 | single target |
| lddt_intra_complex | 3 | Native | 0.94575 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94480 | -0.00095 | -0.00182, +0.00025 |
| lddt_intra_complex | 3 | cuEq | 0.94512 | -0.00064 | -0.00203, +0.00033 |
| lddt_intra_complex | 3 | TPF attention | 0.94420 | -0.00155 | -0.00235, -0.00025 |
| lddt_intra_complex | 3 | TPF multiply | 0.94502 | -0.00074 | -0.00139, +0.00010 |
| lddt_intra_complex | 3 | TPF both | 0.94457 | -0.00119 | -0.00333, -0.00011 |
| lddt_intra_complex | 3 | Native repeat | 0.94482 | -0.00093 | -0.00158, -0.00010 |
| lddt_intra_dna | 1 | Native | 0.76867 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76616 | -0.00251 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76638 | -0.00229 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76721 | -0.00146 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76671 | -0.00196 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76771 | -0.00096 | single target |
| lddt_intra_dna | 1 | Native repeat | 0.76634 | -0.00233 | single target |
| lddt_intra_protein | 1 | Native | 0.98404 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98233 | -0.00171 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98433 | +0.00029 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98138 | -0.00266 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98310 | -0.00094 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98044 | -0.00360 | single target |
| lddt_intra_protein | 1 | Native repeat | 0.98283 | -0.00121 | single target |
| lddt_intra_rna | 1 | Native | 0.95710 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95752 | +0.00042 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95699 | -0.00011 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95696 | -0.00014 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95947 | +0.00237 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95698 | -0.00012 | single target |
| lddt_intra_rna | 1 | Native repeat | 0.95718 | +0.00008 | single target |
| rasa | 1 | Native | 0.54721 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54590 | -0.00132 | single target |
| rasa | 1 | cuEq | 0.53970 | -0.00752 | single target |
| rasa | 1 | TPF attention | 0.54362 | -0.00360 | single target |
| rasa | 1 | TPF multiply | 0.54177 | -0.00545 | single target |
| rasa | 1 | TPF both | 0.54252 | -0.00470 | single target |
| rasa | 1 | Native repeat | 0.54028 | -0.00693 | single target |
| rmsd | 4 | Native | 1.00644 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01426 | +0.00782 | +0.00228, +0.01192 |
| rmsd | 4 | cuEq | 1.02771 | +0.02127 | -0.00028, +0.04282 |
| rmsd | 4 | TPF attention | 1.00289 | -0.00355 | -0.02907, +0.01567 |
| rmsd | 4 | TPF multiply | 1.01990 | +0.01346 | +0.00408, +0.02284 |
| rmsd | 4 | TPF both | 1.00293 | -0.00351 | -0.01357, +0.00233 |
| rmsd | 4 | Native repeat | 1.01830 | +0.01186 | +0.00333, +0.02458 |
