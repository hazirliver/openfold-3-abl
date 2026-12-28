# Do the same ranks draw more power when the GPUs change?

The four controls used the same 3,200 draws, 16 ranks, depth eight and standard optimizer. The [numerical comparison](stack16-adds-768-variation.md) checks the workload. The [five ranks](power-slots-768.md) with highest mean counter watts in 9888 remain fixed. ρ measures Spearman correlation of watts by rank against 9888.

| Control | Same GPUs by rank | ρ | Five vs rest, W | Five vs rest, active pp | Joint readings on five |
|---|---:|---:|---:|---:|---:|
| 9888 | 16/16 | 1.000 | +20.1 | +0.28 | 431/650 |
| 9955 | 16/16 | 0.997 | +20.0 | +0.32 | 413/605 |
| 9552 | 0/16 | 0.182 | +15.5 | +0.08 | 554/1042 |
| 9627 | 0/16 | 0.515 | +17.7 | -0.42 | 505/810 |

## Changing the schedule

- Ranks 0–7 on different GPUs had ρ = -0.024 between 9627 and 9893.
- Ranks 8–15 on the same GPUs had ρ = 0.952 between 9627 and 9893.

This comparison changes the parent checkpoint and training seed. Each correlation uses only eight ranks. The runs did not randomize devices. Board, cooling, host and time effects can be confounded.

## Temperature, clocks and activity

Each correlation below compares time averages across 16 GPUs within one job. The last column counts time with any non-idle clock event on the most affected GPU. The sensors cannot establish whether temperature differences cause power differences or vice versa.

| Job | ρ watts vs °C | ρ watts vs activity | Mean °C range | Lowest mean SM MHz | Max event % |
|---|---:|---:|---:|---:|---:|
| 9552 | 0.947 | -0.076 | 48.0–69.4 | 1979.98 | 0.111 |
| 9627 | 0.794 | -0.418 | 48.1–65.0 | 1979.97 | 0.222 |
| 9888 | 0.806 | 0.003 | 47.0–65.2 | 1980.00 | 0.000 |
| 9889 | 0.794 | 0.215 | 47.2–65.4 | 1980.00 | 0.000 |
| 9955 | 0.818 | 0.082 | 46.7–65.1 | 1980.00 | 0.000 |
| 9954 | 0.812 | 0.403 | 46.9–65.4 | 1979.98 | 0.115 |
| 9893 | 0.859 | -0.368 | 48.0–67.1 | 1979.98 | 0.109 |
| 9892 | 0.862 | 0.276 | 48.2–67.3 | 1980.00 | 0.000 |

The [placement receipt](power-placement-768.json) has rank averages for updates 221–400. Counts use the same 100% activity and ≥630 W threshold. The reader compares devices privately and exports no identifiers.
