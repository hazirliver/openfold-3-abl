# Does the last rank out of gradient sync delay the next update?

In job 10007 rank 3 exited sync **737.97 ms** after the next latest peer on update 240. At 241 the same rank entered sync **823.72 ms before** rank 7, the last arrival. It exited 1.39 ms before rank 0, the last exit.

## Measured across adjacent updates

Each 768-token profile covers eight H100s on one node. The 23 transitions run from 221→222 through 243→244. Update 244 has no measured successor, so it appears only as a destination. Spread is the mean time between the first and last exits on the starting updates. Counts track how often the last rank out was also last at the next sync boundary.

| Job | Exit spread, ms | Last to enter next | Last to exit next |
|---|---:|---:|---:|
| [9718](group-index-batch-768-sync-9718.json) | 18.30 | 4/23 | 2/23 |
| [9723](group-index-batch-768-sync-9723.json) | 10.61 | 3/23 | 7/23 |
| [10007](index-adds-768-clock.json) | 45.63 | 5/23 | 4/23 |

## How much earlier could all ranks reach the next sync?

Cap each rank’s exit time at the second latest, median or earliest exit. Advance each rank’s next entry by its own excess, then select the latest entry again. Each transition starts from observed timings. Values are mean ms per transition. The last row excludes only 240→241.

| Job | Transitions | Second latest | Median | Earliest |
|---|---:|---:|---:|---:|
| 9718 | 23 | 2.01 | 3.10 | 6.56 |
| 9723 | 23 | 0.32 | 1.48 | 4.46 |
| 10007 | 23 | 0.61 | 2.01 | 5.26 |
| 10007 sensitivity | 22 | 0.64 | 2.10 | 5.36 |

At 240→241 removing only the last rank’s excess projects 0.00 ms saved. Moving every exit to the first projects 3.24 ms. Deprioritize a fix limited to the isolated exit.

This model leaves the common sync interval intact. It assumes unchanged rank-local work and no intervening dependencies that propagate the delay to peers. Stream calibration can affect close races. A host stall, collective wait and local processing cannot be separated from these offsets alone. Keep these estimates separate from the [whole sync tail](index-adds-768-clock.md) and clean throughput results.
