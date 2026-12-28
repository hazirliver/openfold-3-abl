# Gradient clipping with indexing, fusion and optimizer batching

[Compiled 10042 → batched 10041](index-optimizer-seed43-768-pair.json) matched 1,600 rank draws over updates 201–400 on eight H100s. Both used seed 43 and background delivery. Batched ran first. Norms above 10 counted as clipped.

The arms clipped 5 and 2 draws, including 1 in common. Their [clipping masks](index-optimizer-seed43-768-clip.json) disagreed on 5 draws across 5 updates. Each byte represents one update with bit zero for rank zero.

| Scalar | Changed draws | First changed update | Mean gap | Max gap |
|---|---:|---:|---:|---:|
| Preclip norm | 1600 | 201 | 0.239047 | 67.069050 |
| Loss | 1600 | 201 | 0.004674 | 0.163229 |

Gaps are absolute differences. Signed changes from compiled to batched were -0.067507 in mean preclip norm, +0.000712 in mean capped norm and +0.000137 in mean loss. Capping each norm at 10 gives a mean absolute gap of 0.166224. Disagreements contribute 0.020780 to this mean. Averaging losses across ranks first gives a mean absolute gap of 0.002689 per update.

The separate [seed-42 replay](index-optimizer-768-smoke.json) checked 6,240 native gradients, 40 optimizer comparisons, 40 resets, 120 SUM reductions and 195,600 EMA fields. Disabled-gradient masks [0, 4, 8, 36, 148] covered 7 rank draws. None of those 40 draws exceeded the clipping threshold, so this smoke leaves rescaling untested. The full runs log scalar norms only. They cannot establish gradient direction or update equivalence.
