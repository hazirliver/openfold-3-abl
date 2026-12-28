# Overlapping CPU decompression at depth 16

CPU job 9648 replayed 16 ranks on one worker. Both arms matched 3,200 batches, 1,220,264 tensors and all 16 final generator states. Total member counts and byte volumes match job 9557. The table covers 2,880 timed draws unless otherwise indicated.

| Measurement | Foreground | Background helper |
|---|---:|---:|
| Mean worker ms/draw | 4011.419 | 4018.313 |
| Slowest rank mean ms | 4503.671 | 4536.802 |
| Mean worker CPU ms | 4022.716 | 4129.862 |
| Path planning ms | 4.628 | 4.635 |
| Foreground parsing ms | 839.245 | 811.321 |
| Helper service ms | 0.000 | 587.741 |
| Helper service before parser ms | 0.000 | 98.899 |
| Members supplied by helper | 0 | 21369 |
| Total members | 27049 | 27049 |
| Missed deadlines | 153 | 141 |
| Largest request slip s | 16.233 | 13.277 |
| Total blocking across ranks s | 576.908 | 506.887 |
| Misses at 9602’s eight late draws | 8 | 8 |
| Blocking at those draws s | 81.176 | 82.894 |
| Longest startup s | 25.093 | 24.491 |
| Peak worker GiB | 7.223 | 7.282 |
| Peak sampled descriptors | 6744 | 6767 |
| Minimum sampled free shared GiB | 1427.270 | 1427.191 |

| Rank | Foreground ms/draw | Helper ms/draw | Service reduction |
|---:|---:|---:|---:|
| 0 | 3734.7 | 3725.7 | +0.24% |
| 1 | 4009.0 | 4042.2 | -0.83% |
| 2 | 3982.2 | 3899.4 | +2.08% |
| 3 | 3914.0 | 3911.5 | +0.07% |
| 4 | 3969.6 | 3994.0 | -0.62% |
| 5 | 3847.8 | 3844.3 | +0.09% |
| 6 | 3786.6 | 3797.1 | -0.28% |
| 7 | 3979.5 | 4094.5 | -2.89% |
| 8 | 4499.5 | 4457.5 | +0.94% |
| 9 | 3924.4 | 3953.3 | -0.74% |
| 10 | 4267.3 | 4211.5 | +1.31% |
| 11 | 4110.5 | 4189.4 | -1.92% |
| 12 | 3701.1 | 3751.0 | -1.35% |
| 13 | 3893.3 | 3875.4 | +0.46% |
| 14 | 4059.5 | 4009.4 | +1.23% |
| 15 | 4503.7 | 4536.8 | -0.74% |

Both arms plan the same archives after each crop. Only the trial starts a helper. Deadlines replay job 9602 relative to the first arrival and include its historical waits. Requests may slip past deadlines. Rank clocks are independent. Service and parsing times overlap. The trial ran second, so warmer files could favor it. Only matched training can establish an end-to-end gain.
