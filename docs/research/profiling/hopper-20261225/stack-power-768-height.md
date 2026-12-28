# Power and workload size at 768 tokens

Seven runs used the same compiled input heights, update order and GPU assignment. Each row covers 1,440 GPU updates. Height is the variable row count of the compiled loss input. Subtract each board’s mean and each update’s mean, then add back the run mean. This removes stable board differences and variation shared across all ranks on an update.

| Job | Power r | W per 1k rows | Omit one board, W per 1k | GPU activity r | Activity points per 1k |
|---|---:|---:|---:|---:|---:|
| 9390 | +0.857 | +7.56 | +7.46 to +7.66 | +0.038 | +0.093 |
| 9518 | +0.870 | +7.55 | +7.45 to +7.79 | +0.018 | +0.040 |
| 9519 | +0.858 | +7.59 | +7.47 to +7.75 | +0.007 | +0.016 |
| 9588 | +0.854 | +7.52 | +7.41 to +7.62 | -0.052 | -0.121 |
| 9589 | +0.854 | +7.48 | +7.35 to +7.63 | -0.003 | -0.008 |
| 9625 | +0.847 | +7.52 | +7.38 to +7.63 | -0.013 | -0.034 |
| 9626 | +0.860 | +7.65 | +7.50 to +7.83 | -0.003 | -0.008 |

Power uses joules from the board counter divided by update duration. GPU activity integrates the utilization gauge, which includes collective waits. The correlations are descriptive. Height varies with other input dimensions, and all runs reuse the same 180 updates.

Three boards in 9626 accounted for 602 of 770 readings (78.2%) at 100% activity and ≥630 W. Rank and board assignments stayed fixed. This experiment cannot separate persistent board differences from rank effects.

In [an earlier trace](stack-compile-768-followup-receiver.md), the rank with the tallest input arrived last in 17 of 24 updates. The power difference can reflect a heavier workload while peers wait. Measure backward and final-rank arrival before attributing a high reading to better GPU execution.

[Original board windows](stack-power-768-adds.json) · [Shape and softmax windows](stack-power-768-height.json) · [Matched training comparison](stack-softmax-768-pair.json)
