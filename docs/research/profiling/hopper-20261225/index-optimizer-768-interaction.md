# Does optimizer batching still help after indexing and fusion?

**Timing criteria for a repeat met.** Require ≥100 ms/update saved, ≥10 of 12 faster blocks and ≥1% higher throughput for the full allocation. Review numerical differences and checkpoint scores separately.

Both pairs ran the standard optimizer first on eight H100s at 768 tokens, seed 42, depth eight. Each window covers 810,930 valid tokens on updates 221–400. Only the second pair uses batched indexing and fused additions.

| Control → batched | Saved ms/update | Timed gain | p95 saved ms | Faster blocks | Omit 30, saved ms | [Slurm s](scorecard-allocations.json) | Full gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| [9490 → 9491](stack-optimizer-768-pair.json) | +225.0 | +2.32% | +321.8 | [12/12](stack-optimizer-768-pair-blocks.json) | +208.1 to +244.8 | 2302 → 2263 | +1.72% |
| [10012 → 10013](index-optimizer-768-pair.json) | +244.0 | +2.67% | +283.3 | [12/12](index-optimizer-768-pair-blocks.json) | +231.5 to +255.4 | 2202 → 2151 | +2.37% |

The change in savings was **+19.0 ms/update** (−3.1 to +36.8 ms omitting the same 30 updates from all four jobs). Positive means more saved after indexing and fusion. Each omission drops two adjacent 15-update blocks and reselects each job's slowest cumulative rank. This range measures sensitivity. The shared launch order and single seed limit attribution.

| Job | Arm | s/update | Valid tokens/s | Active | W/GPU | Joint | 200 updates, s | Clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 9490 | compiled | 9.91690 | 454.29 | 91.84% | 498.3 | 4.71% | 2061.9 | 6 |
| 9491 | batched | 9.69190 | 464.84 | 91.80% | 507.2 | 5.41% | 2016.5 | 2 |
| 10012 | compiled | 9.39311 | 479.62 | 91.87% | 503.8 | 5.08% | 1957.7 | 2 |
| 10013 | batched | 9.14913 | 492.41 | 92.81% | 513.9 | 5.66% | 1909.1 | 3 |

p95 uses the slowest rank per update. Activity includes collectives. Watts use board energy counters. Joint counts samples with 100% activity and ≥630 W on the same GPU. Clips count norms above 10 in 1,600 draws. Full gain includes setup, all 200 updates and checks.

## Historical comparisons

9981 used the same configuration as the new control. The earlier record, 9626, used batched optimizer work and a different softmax path. Positive savings favor the new run. Placement, order and other conditions can differ across jobs. Only the within-pair comparisons isolate the optimizer change.

| Reference → new | Saved ms/update | Timed gain | Omit 30, saved ms |
|---|---:|---:|---:|
| [9981](index-adds-768-pair.json) → 10012 | −27.46 | −0.29% | −40.02 to −15.77 |
| [9981](index-adds-768-pair.json) → 10013 | +216.52 | +2.37% | +204.42 to +233.84 |
| [9626](stack-softmax-768-pair.json) → 10013 | +102.06 | +1.12% | +88.17 to +114.39 |

## Step 400 checkpoint screen

The first table compares 10013 against the listed reference. Only 10012 is the matched control. Job 9981 used the same configuration as 10012. All three jobs used training seed 42. The four targets and five evaluation seeds give a small screen for regressions.

| Reference | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one evaluation seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [10012](index-optimizer-768-pair.json) | +244.0 | +2.67% | [12/12](index-optimizer-768-pair-blocks.json) | [−0.000141](index-optimizer-768-quality.json) | −0.015309 | −0.000578 to +0.000156 |
| [9981](index-adds-768-pair.json) | +216.5 | +2.37% | [12/12](index-adds-768-pair-blocks.json) | [−0.000364](index-adds-768-quality.json) | −0.009090 | −0.000558 to −0.000074 |

Selection improved on 2/5 evaluation seeds against 10012. [Deltas for seeds 0–4](index-optimizer-768-quality.json) were −0.001328, +0.001606, −0.000501, −0.000488, +0.000006.

### Variation between controls

The following row compares 10012 to 9981 with the same column definitions.

| Reference | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one evaluation seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [9981](index-adds-768-pair.json) | −27.5 | −0.29% | [5/12](index-adds-768-pair-blocks.json) | [−0.000223](index-adds-768-quality.json) | +0.006218 | −0.000714 to +0.000504 |
