# Optimizer batching on eight H100s at 768 tokens

Across both seeds each arm processed 1,631,544 timed valid tokens. Pooling elapsed seconds gives **479.1 → 492.5 valid tokens/s (+2.80%)** during timing, +2.71% throughput over all 400 updates and +2.44% over both complete allocations per arm.

All arrows compare compiled → batched. The compiled arm ran first on seed 42. The batched arm ran first on seed 43. Both used batched indexing, fused additions and depth-eight background delivery. Training seed and order changed together, so their effects cannot be separated.

| Seed | Jobs | s/update | Valid tokens/s | Saved ms/update | Timed gain | Faster blocks | Omit 30, saved ms | Timing criteria |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 42 | [10012 → 10013](index-optimizer-768-pair.json) | 9.3931 → 9.1491 | 479.6 → 492.4 | +244.0 | +2.67% | [12/12](index-optimizer-768-pair-blocks.json) | +231.5 to +255.4 | Met |
| 43 | [10042 → 10041](index-optimizer-seed43-768-pair.json) | 9.5263 → 9.2553 | 478.6 → 492.6 | +271.0 | +2.93% | [12/12](index-optimizer-seed43-768-pair-blocks.json) | +252.4 to +289.1 | Met |

Timing uses the slowest cumulative rank over updates 221–400. Each omission drops two adjacent 15-update blocks and reselects that rank. The original timing criteria require ≥100 ms/update saved, ≥10 faster blocks and ≥1% higher throughput over the full allocation.

| Seed | All 200 updates, s | Gain | [Slurm s](scorecard-allocations.json) | Full gain | Full seconds saved |
|---|---:|---:|---:|---:|---:|
| 42 | 1957.7 → 1909.1 | +2.55% | 2202 → 2151 | +2.37% | +51 |
| 43 | 1994.5 → 1939.0 | +2.86% | 2240 → 2185 | +2.52% | +55 |

Seed 42 has two runs of the same control configuration. Relative to [9981](index-adds-768-pair.json), 10012 changed throughput by −0.29% (−27.5 ms saved/update). Against 9981, batched job 10013 changed throughput by +2.37%. The two controls differed by [−0.000223 in selection](index-adds-768-quality.json). Placement and run order could affect these comparisons.

## GPU activity and power

| Seed | Active % | Δ points | W/GPU | Δ W/GPU | % of 700 W | 100% active, % | 100% active and ≥630 W, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| [42](index-optimizer-768-power.json) | 91.87 → 92.81 | +0.94 | 503.8 → 513.9 | +10.1 | 72.0 → 73.4 | 75.7 → 77.5 | 5.08 → 5.66 |
| [43](index-optimizer-seed43-768-power.json) | 91.70 → 92.06 | +0.36 | 505.6 → 516.6 | +11.0 | 72.2 → 73.8 | 75.7 → 76.1 | 5.45 → 5.03 |
| Both | 91.79 → 92.44 | +0.65 | 504.7 → 515.2 | +10.5 | 72.1 → 73.6 | 75.7 → 76.8 | 5.26 → 5.34 |

GPU activity includes collective waits. Each GPU contributes in proportion to its timed duration. Watts equal total counter energy divided by total GPU seconds. The last two columns show shares of samples taken roughly every two seconds.

## Clipping and step 400 checkpoints

Over all 3,200 matched rank draws per arm, norms exceeded 10 on 7 → 5 draws. The arms clipped 2 in common and disagreed on 8. By training seed, [seed 42](index-optimizer-768-clip.json) 2 → 3 (3 disagreements), [seed 43](index-optimizer-seed43-768-clip.json) 5 → 2 (5 disagreements). Scalar norms cannot establish gradient equivalence.

| Train seed | Evaluation | Δ selection ↑ | Positive seeds | Omit one evaluation seed, Δ selection | Δ RMSD ↓ |
|---|---|---:|---:|---:|---:|
| 42 | [10036](index-optimizer-768-quality.json) | −0.000141 | 2/5 | −0.000578 to +0.000156 | −0.015309 |
| 43 | [10055](index-optimizer-seed43-768-quality.json) | +0.001683 | 3/5 | −0.000338 to +0.003335 | −0.001548 |

Deltas subtract the matched control. Four targets and five evaluation seeds per checkpoint provide a limited screen for regressions. Omission ranges describe sensitivity to evaluation seed.

Giving both training seeds equal weight, the mean selection change was **+0.000771**. Omitting the same evaluation seed from both pairs in turn gives −0.000458 to +0.001642. This range measures sensitivity to the five evaluation seeds. It cannot establish equivalent training quality.
