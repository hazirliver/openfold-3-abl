# OpenFold3 · 384 tokens · 2×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +4.80% | +0.000 | +0.00050 |
| Triton | -1.09% | +0.000 | +0.00030 |
| cuEq | -4.01% | -0.018 | +0.00146 |
| TPF attention | -1.59% | +0.000 | +0.00203 |
| TPF multiply | +1.39% | +0.000 | +0.00063 |
| TPF both | -3.99% | +0.000 | +0.00066 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 8.4114 | 1.0000× | 653.3 | 25.08 | 0 | 1.056 |
| Triton | 1 | 7.9382 | 1.0596× | 692.3 | 25.08 | 0.021501 | 1.061 |
| cuEq | 1 | 7.7042 | 1.0918× | 713.3 | 25.10 | 0.020076 | 1.101 |
| TPF attention | 1 | 7.8987 | 1.0649× | 695.7 | 25.08 | 0.017529 | 1.043 |
| TPF multiply | 1 | 8.1376 | 1.0336× | 675.3 | 25.08 | 0.034294 | 1.056 |
| TPF both | 1 | 7.7056 | 1.0916× | 713.2 | 25.08 | 0.014391 | 1.07 |
| torch.compile | 1 | 8.0261 | 1.0480× | 684.7 | 25.08 | 0.02823 | 1.047 |

## Candidate evidence

Candidate torch.compile · 2 changed files. The JSON plan contains before and after SHA-256 hashes.

Changed file `openfold3/core/model/layers/triangular_attention.py`
Changed file `openfold3/core/model/layers/triangular_multiplicative_update.py`

First-batch calls to openfold3.core.model.layers.triangular_attention:TriangleAttention.forward on rank zero by round were [376].

First-batch calls to openfold3.core.model.layers.triangular_multiplicative_update:TriangleMultiplicativeUpdate.forward on rank zero by round were [376].

## Native triangle forwards with torch.compile

Default Inductor settings on attention and multiplication only. Cold times include compilation and normal training. Timed updates include any later compilation. Counts show the range across ranks after 20 updates and the maximum additional graphs through update 200.

| Arm | Round | First update s | First 20 s | All 200 s | Graphs | Generated kernels | Later graphs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 21.31 | 175.24 | 1689.22 | – | – | – |
| Triton | 1 | 34.10 | 170.99 | 1599.82 | – | – | – |
| cuEq | 1 | 31.07 | 162.92 | 1549.64 | – | – | – |
| TPF attention | 1 | 19.91 | 161.13 | 1582.88 | – | – | – |
| TPF multiply | 1 | 20.87 | 167.38 | 1632.11 | – | – | – |
| TPF both | 1 | 19.72 | 157.12 | 1544.11 | – | – | – |
| torch.compile | 1 | 113.63 | 254.42 | 1699.12 | 16–16 | 324–324 | 0 |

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
| dockq_protein_protein_w | 1 | Native | 0.94518 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | Triton | 0.94562 | +0.00044 | single target |
| dockq_protein_protein_w | 1 | cuEq | 0.94528 | +0.00010 | single target |
| dockq_protein_protein_w | 1 | TPF attention | 0.94574 | +0.00056 | single target |
| dockq_protein_protein_w | 1 | TPF multiply | 0.94765 | +0.00247 | single target |
| dockq_protein_protein_w | 1 | TPF both | 0.94534 | +0.00015 | single target |
| dockq_protein_protein_w | 1 | torch.compile | 0.94539 | +0.00021 | single target |
| gdt_ts | 4 | Native | 0.91529 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | Triton | 0.91499 | -0.00031 | -0.00059, -0.00003 |
| gdt_ts | 4 | cuEq | 0.91487 | -0.00042 | -0.00279, +0.00281 |
| gdt_ts | 4 | TPF attention | 0.91429 | -0.00101 | -0.00273, +0.00118 |
| gdt_ts | 4 | TPF multiply | 0.91466 | -0.00063 | -0.00184, +0.00014 |
| gdt_ts | 4 | TPF both | 0.91463 | -0.00066 | -0.00139, -0.00019 |
| gdt_ts | 4 | torch.compile | 0.91511 | -0.00019 | -0.00057, +0.00031 |
| lddt_inter_protein_ligand | 1 | Native | 0.86605 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | Triton | 0.86493 | -0.00112 | single target |
| lddt_inter_protein_ligand | 1 | cuEq | 0.85529 | -0.01076 | single target |
| lddt_inter_protein_ligand | 1 | TPF attention | 0.85339 | -0.01266 | single target |
| lddt_inter_protein_ligand | 1 | TPF multiply | 0.86522 | -0.00083 | single target |
| lddt_inter_protein_ligand | 1 | TPF both | 0.86737 | +0.00132 | single target |
| lddt_inter_protein_ligand | 1 | torch.compile | 0.86618 | +0.00012 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.94869 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | Triton | 0.94997 | +0.00128 | single target |
| lddt_inter_protein_protein | 1 | cuEq | 0.95005 | +0.00135 | single target |
| lddt_inter_protein_protein | 1 | TPF attention | 0.95082 | +0.00212 | single target |
| lddt_inter_protein_protein | 1 | TPF multiply | 0.94990 | +0.00121 | single target |
| lddt_inter_protein_protein | 1 | TPF both | 0.94873 | +0.00004 | single target |
| lddt_inter_protein_protein | 1 | torch.compile | 0.95040 | +0.00171 | single target |
| lddt_intra_complex | 3 | Native | 0.94547 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | Triton | 0.94523 | -0.00024 | -0.00048, +0.00011 |
| lddt_intra_complex | 3 | cuEq | 0.94485 | -0.00062 | -0.00146, +0.00015 |
| lddt_intra_complex | 3 | TPF attention | 0.94477 | -0.00070 | -0.00155, -0.00003 |
| lddt_intra_complex | 3 | TPF multiply | 0.94505 | -0.00042 | -0.00076, -0.00021 |
| lddt_intra_complex | 3 | TPF both | 0.94508 | -0.00039 | -0.00064, +0.00007 |
| lddt_intra_complex | 3 | torch.compile | 0.94544 | -0.00003 | -0.00025, +0.00033 |
| lddt_intra_dna | 1 | Native | 0.76512 | +0.00000 | single target |
| lddt_intra_dna | 1 | Triton | 0.76414 | -0.00098 | single target |
| lddt_intra_dna | 1 | cuEq | 0.76347 | -0.00165 | single target |
| lddt_intra_dna | 1 | TPF attention | 0.76428 | -0.00084 | single target |
| lddt_intra_dna | 1 | TPF multiply | 0.76396 | -0.00116 | single target |
| lddt_intra_dna | 1 | TPF both | 0.76546 | +0.00035 | single target |
| lddt_intra_dna | 1 | torch.compile | 0.76481 | -0.00031 | single target |
| lddt_intra_protein | 1 | Native | 0.98328 | +0.00000 | single target |
| lddt_intra_protein | 1 | Triton | 0.98355 | +0.00027 | single target |
| lddt_intra_protein | 1 | cuEq | 0.98355 | +0.00027 | single target |
| lddt_intra_protein | 1 | TPF attention | 0.98346 | +0.00018 | single target |
| lddt_intra_protein | 1 | TPF multiply | 0.98269 | -0.00060 | single target |
| lddt_intra_protein | 1 | TPF both | 0.98269 | -0.00060 | single target |
| lddt_intra_protein | 1 | torch.compile | 0.98381 | +0.00052 | single target |
| lddt_intra_rna | 1 | Native | 0.95982 | +0.00000 | single target |
| lddt_intra_rna | 1 | Triton | 0.95911 | -0.00071 | single target |
| lddt_intra_rna | 1 | cuEq | 0.95890 | -0.00092 | single target |
| lddt_intra_rna | 1 | TPF attention | 0.95850 | -0.00131 | single target |
| lddt_intra_rna | 1 | TPF multiply | 0.95906 | -0.00076 | single target |
| lddt_intra_rna | 1 | TPF both | 0.95983 | +0.00001 | single target |
| lddt_intra_rna | 1 | torch.compile | 0.95908 | -0.00074 | single target |
| rasa | 1 | Native | 0.54189 | +0.00000 | single target |
| rasa | 1 | Triton | 0.54303 | +0.00114 | single target |
| rasa | 1 | cuEq | 0.54380 | +0.00191 | single target |
| rasa | 1 | TPF attention | 0.54013 | -0.00176 | single target |
| rasa | 1 | TPF multiply | 0.54213 | +0.00024 | single target |
| rasa | 1 | TPF both | 0.54021 | -0.00169 | single target |
| rasa | 1 | torch.compile | 0.54259 | +0.00069 | single target |
| rmsd | 4 | Native | 1.00957 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | Triton | 1.01581 | +0.00624 | +0.00006, +0.01676 |
| rmsd | 4 | cuEq | 1.01341 | +0.00383 | -0.00326, +0.00970 |
| rmsd | 4 | TPF attention | 1.00923 | -0.00034 | -0.01079, +0.00544 |
| rmsd | 4 | TPF multiply | 1.01123 | +0.00165 | -0.00040, +0.00371 |
| rmsd | 4 | TPF both | 1.01006 | +0.00049 | -0.00219, +0.00317 |
| rmsd | 4 | torch.compile | 1.00893 | -0.00064 | -0.00614, +0.00514 |
