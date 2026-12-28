# Does the fusion comparison depend on the four evaluation cases?

With the standard optimizer, all three comparisons had lower selection with fusion. Each changes sign in one of the four omissions. Only the 16-GPU comparison retains lower RMSD after every omission. Keep fusion optional pending broader checks.

Each row compares two step-400 checkpoints on the same draws. Values are fused minus original. Higher selection and lower RMSD are favorable. The ranges cover four ways to keep three cases, with all five evaluation seeds in every case. These are sensitivity checks on the same checkpoints.

| Evaluation | GPUs | Optimizer | Training seed | Selection | Three cases | RMSD | Three cases |
|---|---:|---|---:|---:|---:|---:|---:|
| [9572](stack-adds-768-quality.json) | 8 | Standard | 42 | -0.001008 | -0.001807 to +0.000369 | -0.018144 | -0.028827 to +0.006294 |
| [9624](stack-loop-adds-768-quality.json) | 8 | Batched | 42 | -0.000450 | -0.001659 to +0.000507 | -0.001774 | -0.004473 to +0.002178 |
| [9704](stack-seed43-adds-768-quality.json) | 8 | Batched | 43 | +0.001125 | +0.000488 to +0.002202 | +0.002757 | -0.006663 to +0.007870 |
| [9952](stack-seed43-plain-adds-768-quality.json) | 8 | Standard | 43 | -0.000423 | -0.000624 to +0.000279 | -0.006471 | -0.010719 to +0.001188 |
| [9982](stack16-adds-768-quality.json) | 16 | Standard | 42 | -0.000351 | -0.000536 to +0.000066 | -0.007289 | -0.010563 to -0.003242 |

## Why the selection sign changes

Each omission leaves four or five of the six eligible metrics. First keep all four cases and restrict the weighted score to the metrics that survive the omission. Then drop the case and recompute each metric over its remaining observations. The first step reproduced all 20 selection differences exactly. The second step changed none. The sign changes therefore reflect which metrics the panel supports. RMSD covers every case.

For the two-node run, [dropping one evaluation seed](stack16-adds-768-transfer.md) retained a negative selection difference. Repeating the same four cases with more seeds cannot address their limited metric coverage.

[Anonymous, independently sorted differences](adds-omissions.json) · [Reader and report](../../../../scripts/openbind/profiling/adds_omissions.py)
