# Gradient clipping with indexing, fusion and optimizer batching

[Compiled 10012 → batched 10013](index-optimizer-768-pair.json) matched 1,600 rank draws over updates 201–400 on eight H100s. Both used seed 42 and background delivery. Norms above 10 counted as clipped.

The arms clipped 2 and 3 draws, including 1 in common. Their [clipping masks](index-optimizer-768-clip.json) disagreed on 3 draws across 3 updates. Each byte represents one update with bit zero for rank zero.

| Scalar | Changed draws | First changed update | Mean gap | Max gap |
|---|---:|---:|---:|---:|
| Preclip norm | 1600 | 201 | 0.157856 | 21.042468 |
| Loss | 1600 | 201 | 0.004623 | 0.296471 |

Gaps are absolute differences. Capping each norm at 10 gives a mean of 0.142626. Disagreements contribute 0.017408 to this mean. Averaging losses across ranks first gives a mean absolute gap of 0.002637 per update.

The separate [five-update smoke](index-optimizer-768-smoke.json) checked 6,240 native gradients, 40 optimizer comparisons, 40 resets, 120 SUM reductions and 195,600 EMA fields. Disabled-gradient masks [0, 4, 8, 36, 148] covered 7 rank draws. None of those 40 draws exceeded the clipping threshold, so this smoke leaves rescaling untested. The full runs log scalar norms only. They cannot establish gradient direction or update equivalence.
