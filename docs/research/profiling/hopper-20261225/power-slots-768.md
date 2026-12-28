# Which H100 slots account for readings at full activity and ≥630 W?

Slots **4, 12, 15, 0, 11** had the highest mean counter power in job 9888 over updates 221–400. We tracked those five positions across the other jobs. Slots denote global ranks 0–7 and 8–15 on two workers. A joint reading records 100% GPU activity and at least 630 W (90% of the board limit) in the same sample.

- Across 3 jobs on the **same workers** (seed 42), these slots contributed 13,295/42,552 (31.2%) of samples and **1,289/1,954 (66.0%)** of joint readings. Compared with the remaining slots, the differences were +20.0 W and +0.29 percentage points of GPU activity.
- Across 2 jobs on the **other workers** (seed 43), these slots contributed 9,087/29,088 (31.2%) of samples and **888/1,793 (49.5%)** of joint readings. Compared with the remaining slots, the differences were +11.4 W and +0.14 percentage points of GPU activity.

The pooled comparisons exclude job 9888. The table includes it to show the starting distribution.

| Job | Seed | Selected samples | Selected joint readings | Slot mean W range | Top five retained | ρ vs 9888 |
|---|---:|---:|---:|---:|---:|---:|
| [9888 control](group-index-batch-768-2x8-power.json) | 42 | 4,518/14,455 (31.3%) | 431/650 (66.3%) | 468.7–507.8 | 5/5 | 1.000 |
| [9889 indexed](group-index-batch-768-2x8-power.json) | 42 | 4,421/14,150 (31.2%) | 404/638 (63.3%) | 476.7–516.1 | 4/5 | 0.997 |
| [9955 original](stack16-adds-768-power.json) | 42 | 4,528/14,491 (31.2%) | 413/605 (68.3%) | 467.1–506.6 | 5/5 | 0.997 |
| [9954 fused](stack16-adds-768-power.json) | 42 | 4,346/13,911 (31.2%) | 472/711 (66.4%) | 467.2–507.1 | 4/5 | 0.991 |
| [9893 control](group-index-batch-768-2x8-seed43-power.json) | 43 | 4,586/14,681 (31.2%) | 427/864 (49.4%) | 477.0–511.4 | 3/5 | 0.221 |
| [9892 indexed](group-index-batch-768-2x8-seed43-power.json) | 43 | 4,501/14,407 (31.2%) | 461/929 (49.6%) | 484.6–517.9 | 3/5 | 0.232 |

Spearman ρ compares the ordering of all 16 slots by mean counter watts. Within each pair the correlations were 9888 and 9889 (0.997), 9955 and 9954 (0.994), 9893 and 9892 (0.994).

Each cell below compares the **selected five / remaining eleven**. Counter watts divide total joules by total GPU seconds. GPU activity is time weighted. Full and joint rates use each group’s own sample count.

| Job | Counter W/GPU | GPU active % | Full % | Joint % |
|---|---:|---:|---:|---:|
| 9888 | 504.1 / 483.9 | 91.86 / 91.58 | 76.6 / 75.4 | 9.54 / 2.20 |
| 9889 | 512.0 / 492.0 | 92.31 / 92.29 | 76.4 / 76.3 | 9.14 / 2.41 |
| 9955 | 502.6 / 482.6 | 91.78 / 91.47 | 76.1 / 75.3 | 9.12 / 1.93 |
| 9954 | 503.0 / 483.0 | 91.78 / 91.26 | 75.7 / 74.4 | 10.86 / 2.50 |
| 9893 | 499.3 / 487.9 | 91.55 / 91.81 | 76.1 / 76.2 | 9.31 / 4.33 |
| 9892 | 506.4 / 495.0 | 92.60 / 92.05 | 77.0 / 76.7 | 10.24 / 4.72 |

The [placement check](../../hopper-plan.md#two-node-board-placement) links the seed-42 jobs to the same devices by rank. Seed 43 uses different devices at each rank, a different schedule and another parent checkpoint. These comparisons cannot separate worker, input and software effects. Two-second samples can miss short peaks and collective waits can count as activity.
