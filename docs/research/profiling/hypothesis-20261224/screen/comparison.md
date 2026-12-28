# OpenFold3 · 384 tokens · 1×8 H100 · 1 matched round(s)

Native reference `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Candidate uses native dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.

## Candidate versus each implementation

Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.

| Compared with | Throughput change | Peak GiB change | Selection score change |
|---|---:|---:|---:|
| Native | +7.09% | +0.000 | -0.00016 |

![Performance](performance.svg)

| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1 | 7.8216 | 1.0000× | 351.1 | 24.18 | 0 | 1.133 |
| torch.compile | 1 | 7.3037 | 1.0709× | 376.0 | 24.18 | 0.069814 | 1.108 |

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
| Native | 1 | 14.03 | 158.40 | 1566.28 | – | – | – |
| torch.compile | 1 | 106.03 | 236.64 | 1551.27 | 16–16 | 324–324 | 0 |

![Loss](loss.svg)

## Checkpoint quality

Smoke check only. Round 1 EMA, 1 evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.

![Validation](quality.svg)

| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |
|---|---:|---|---:|---:|---|
| dockq_protein_protein_w | 1 | Native | 0.95084 | +0.00000 | single target |
| dockq_protein_protein_w | 1 | torch.compile | 0.95068 | -0.00016 | single target |
| gdt_ts | 4 | Native | 0.91179 | +0.00000 | +0.00000, +0.00000 |
| gdt_ts | 4 | torch.compile | 0.91317 | +0.00138 | -0.00060, +0.00386 |
| lddt_inter_protein_ligand | 1 | Native | 0.86720 | +0.00000 | single target |
| lddt_inter_protein_ligand | 1 | torch.compile | 0.85586 | -0.01134 | single target |
| lddt_inter_protein_protein | 1 | Native | 0.95420 | +0.00000 | single target |
| lddt_inter_protein_protein | 1 | torch.compile | 0.96334 | +0.00914 | single target |
| lddt_intra_complex | 3 | Native | 0.94458 | +0.00000 | +0.00000, +0.00000 |
| lddt_intra_complex | 3 | torch.compile | 0.94275 | -0.00182 | -0.00303, -0.00024 |
| lddt_intra_dna | 1 | Native | 0.77095 | +0.00000 | single target |
| lddt_intra_dna | 1 | torch.compile | 0.76923 | -0.00172 | single target |
| lddt_intra_protein | 1 | Native | 0.98640 | +0.00000 | single target |
| lddt_intra_protein | 1 | torch.compile | 0.98289 | -0.00351 | single target |
| lddt_intra_rna | 1 | Native | 0.95261 | +0.00000 | single target |
| lddt_intra_rna | 1 | torch.compile | 0.95189 | -0.00072 | single target |
| rasa | 1 | Native | 0.54913 | +0.00000 | single target |
| rasa | 1 | torch.compile | 0.54975 | +0.00062 | single target |
| rmsd | 4 | Native | 1.03235 | +0.00000 | +0.00000, +0.00000 |
| rmsd | 4 | torch.compile | 1.03359 | +0.00124 | -0.00269, +0.00478 |
