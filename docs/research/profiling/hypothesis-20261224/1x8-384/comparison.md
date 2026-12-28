# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +6.39% | +0.000 | +0.00034 |
| Triton | -1.23% | +0.000 | -0.00074 |
| cuEq | -4.35% | -0.018 | +0.00042 |
| TPF attention | -2.22% | +0.000 | +0.00011 |
| TPF multiply | +1.16% | +0.000 | +0.00070 |
| TPF both | -4.69% | +0.000 | +0.00069 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.0001 | 1.0000× | 343.2 | 24.18 | 0 | 1.238 |
| Triton | 1 | 7.4267 | 1.0772× | 369.7 | 24.18 | 0.040043 | 1.107 |
| cuEq | 1 | 7.1921 | 1.1123× | 381.8 | 24.20 | 0.038243 | 1.124 |
| TPF attention | 1 | 7.3521 | 1.0881× | 373.5 | 24.18 | 0.072154 | 1.12 |
| TPF multiply | 1 | 7.6067 | 1.0517× | 361.0 | 24.18 | 0.037569 | 1.115 |
| TPF both | 1 | 7.1669 | 1.1163× | 383.2 | 24.18 | 0.032463 | 1.161 |
| torch.compile | 1 | 7.5194 | 1.0639× | 365.2 | 24.18 | 0.037767 | 1.097 |

## Candidate evidence

Candidate torch.compile · 2 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/layers/triangular_attention.py`
Changed file `openfold3/core/model/layers/triangular_multiplicative_update.py`

## Native triangle forwards with torch.compile

Default Inductor settings on attention and multiplication only. Cold times include compilation and normal training. Timed updates include any later compilation. Counts show the range across ranks after 20 updates and the maximum additional graphs through update 200.

| Arm | Round | First update s | First 20 s | All 200 s | Graphs | Generated kernels | Later graphs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 14.09 | 159.82 | 1599.82 | – | – | – |
| Triton | 1 | 26.53 | 158.27 | 1495.04 | – | – | – |
| cuEq | 1 | 23.03 | 148.24 | 1442.78 | – | – | – |
| TPF attention | 1 | 14.32 | 144.15 | 1467.50 | – | – | – |
| TPF multiply | 1 | 13.71 | 148.92 | 1518.08 | – | – | – |
| TPF both | 1 | 12.59 | 135.53 | 1425.56 | – | – | – |
| torch.compile | 1 | 110.83 | 243.16 | 1596.63 | 16–16 | 324–326 | 0 |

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
| torch.compile | 1 | 0 / 0 | 0 / 0 |

## Checkpoint quality

Smoke check only. Round 1 EMA, 5 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.94489 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94568 | +0.00078 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94526 | +0.00037 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94575 | +0.00086 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94437 | -0.00052 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94619 | +0.00130 | single target |
| dockq_protein_protein_w | 1 | torch.compile | 0.94603 | +0.00114 | single target |
| gdt_ts | 4 | Native | 0.91486 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91311 | -0.00175 | -0.00459, +0.00092 |
| gdt_ts | 4 | cuEq | 0.91544 | +0.00057 | -0.00342, +0.00587 |
| gdt_ts | 4 | TPF attention | 0.91376 | -0.00110 | -0.00363, +0.00073 |
| gdt_ts | 4 | TPF multiply | 0.91496 | +0.00010 | -0.00106, +0.00145 |
| gdt_ts | 4 | TPF both | 0.91397 | -0.00090 | -0.00268, +0.00027 |
| gdt_ts | 4 | torch.compile | 0.91484 | -0.00002 | -0.00146, +0.00198 |
| lddt_inter_protein_ligand | 1 | Native | 0.86237 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86890 | +0.00652 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.86654 | +0.00416 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.86500 | +0.00262 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86645 | +0.00408 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86030 | -0.00207 | single target |
| lddt_inter_protein_ligand | 1 | torch.compile | 0.86837 | +0.00599 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94807 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.95184 | +0.00377 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.94652 | -0.00155 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.94943 | +0.00137 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94758 | -0.00049 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94875 | +0.00068 | single target |
| lddt_inter_protein_protein | 1 | torch.compile | 0.95095 | +0.00288 | single target |
| lddt_intra_complex | 3 | Native | 0.94524 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94477 | -0.00048 | -0.00066, -0.00033 |
| lddt_intra_complex | 3 | cuEq | 0.94468 | -0.00057 | -0.00083, -0.00040 |
| lddt_intra_complex | 3 | TPF attention | 0.94460 | -0.00064 | -0.00169, +0.00019 |
| lddt_intra_complex | 3 | TPF multiply | 0.94512 | -0.00012 | -0.00078, +0.00051 |
| lddt_intra_complex | 3 | TPF both | 0.94466 | -0.00058 | -0.00102, -0.00021 |
| lddt_intra_complex | 3 | torch.compile | 0.94454 | -0.00070 | -0.00136, -0.00020 |
| lddt_intra_dna | 1 | Native | 0.76638 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76609 | -0.00028 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76547 | -0.00091 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76585 | -0.00053 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76668 | +0.00031 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76655 | +0.00018 | single target |
| lddt_intra_dna | 1 | torch.compile | 0.76614 | -0.00023 | single target |
| lddt_intra_protein | 1 | Native | 0.98438 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98346 | -0.00092 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98339 | -0.00098 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98280 | -0.00158 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98362 | -0.00075 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98341 | -0.00097 | single target |
| lddt_intra_protein | 1 | torch.compile | 0.98290 | -0.00148 | single target |
| lddt_intra_rna | 1 | Native | 0.95673 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95761 | +0.00088 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95782 | +0.00110 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95698 | +0.00025 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95640 | -0.00033 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95612 | -0.00060 | single target |
| lddt_intra_rna | 1 | torch.compile | 0.95626 | -0.00046 | single target |
| rasa | 1 | Native | 0.54297 | +0.00000 | single target |
| rasa | 1 | Triton | 0.53812 | -0.00486 | single target |
| rasa | 1 | cuEq | 0.54183 | -0.00114 | single target |
| rasa | 1 | TPF attention | 0.54244 | -0.00053 | single target |
| rasa | 1 | TPF multiply | 0.53890 | -0.00407 | single target |
| rasa | 1 | TPF both | 0.54376 | +0.00078 | single target |
| rasa | 1 | torch.compile | 0.53774 | -0.00523 | single target |
| rmsd | 4 | Native | 1.01803 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.02344 | +0.00541 | -0.01353, +0.02435 |
| rmsd | 4 | cuEq | 1.01386 | -0.00417 | -0.03501, +0.02146 |
| rmsd | 4 | TPF attention | 1.02489 | +0.00686 | -0.00056, +0.01846 |
| rmsd | 4 | TPF multiply | 1.01742 | -0.00061 | -0.00319, +0.00194 |
| rmsd | 4 | TPF both | 1.02093 | +0.00290 | -0.00703, +0.01341 |
| rmsd | 4 | torch.compile | 1.01771 | -0.00032 | -0.01525, +0.00885 |
