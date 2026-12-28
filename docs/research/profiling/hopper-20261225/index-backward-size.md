# Which backward work grows with the number of atoms?

[Job 9359](stack-compile-768-step-cost.json), rank zero, updates 233–237.
In thousands of [compiled loss rows](stack-power-768-height.json), the median
cost of [four repeated reductions](stack-compile-768-shape-budget.json)
was 2.014 ms per squared unit. After subtracting their actual kernel times,
remaining GPU work rose 34.82 ms per additional thousand rows.
Copies and casts account for 9.67 ms of that slope,
pointwise kernels 8.47 ms and layer normalization
3.84 ms. Together that is 63.1%.
The families describe launch symbols. They do not identify source tensors.

## Do these rates explain differences between ranks?

These checks use the other 18 complete intervals, 222–232 and 238–244.
The three jobs repeat the same draws. Subtract the eight-rank mean at
each update from both observed backward time and predicted cost. The first
two columns give squared error reduction versus predicting equal times.
The last compares the combined prediction with the quadratic one alone.

| Job | Four reductions | Plus remaining slope | Residual error removed |
|---|---:|---:|---:|
| 9718 | 63.7% | 97.3% | 92.5% |
| 9723 | 63.5% | 97.4% | 93.0% |
| 10007 | 63.5% | 97.8% | 94.1% |

## Estimated milliseconds to the last sync arrival

For each interval 222–244, move each rank earlier by its own estimated
saving, then find the last arrival again. The three families receive credit
only for work above the shortest draw in the update. The combined column
applies both reductions before choosing the last rank. The final column
omits the [unusual synchronization at 240 and its successor](index-sync-carryover.md).

| Job | Halve four reductions | Halve three families’ excess | Both | Omit 240–241 |
|---|---:|---:|---:|---:|
| [9718](index-phase-windows-9718.json) | 76.7 | 75.1 | 151.8 | 154.8 |
| [9723](index-phase-windows-9723.json) | 69.1 | 69.3 | 136.9 | 140.4 |
| [10007](index-phase-windows-10007.json) | 63.2 | 66.8 | 130.0 | 133.4 |

A 1% throughput gain on [9981](index-adds-768-pair.json) needs 92.73 ms.
If the four reductions become twice as fast, the model still needs
22.1% of the three families’ excess in 10007 before any new overhead.
Next check for repeated copy, pointwise and normalization
sequences with the same changing shape in the archived trace.

These estimates use five calibration points. Of 23 intervals, 4 include
heights above the fitted range and 20 include heights below it.
Correlation can reflect other input properties or concurrent work. Removing
a fraction of a fitted slope may be infeasible. Time saved at sync entry
also depends on what happens after the barrier.
