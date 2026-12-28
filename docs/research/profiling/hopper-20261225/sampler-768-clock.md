# Sampling with checked input packing and reuse

The first 40 rank updates matched [replay 10039](sampler-768-smoke.json) on atom counts, mask and transfer decisions, schedule usage, cache hits and payload. The timing path has no output replay.

Across 44 updates trial 10040 had 352 indexed broadcasts, 0 fallback calls, 352 mask omissions, 8 schedule builds and 344 cache hits. Atom, encoder norm and decoder norm hits were 6,688, 6,688 and 6,688. The largest cache held 344.53 MiB excluding allocator overhead.

Timing compares the last 24 updates of 10007 and 10040.

| Job | Host ms | Stream ms | Entry delay ms | Exit delay ms | Sampler active | Counter power |
|---|---:|---:|---:|---:|---:|---:|
| 10007 | 871.38 | 765.38 | 106.01 | 0.01 | 74.05% | 347 W |
| 10040 | 816.42 | 710.07 | 106.36 | 0.01 | 73.10% | 350 W |

| Job | Overall active | Counter power | Direct power | Overall joint | Sampler direct power | Sampler joint |
|---|---:|---:|---:|---:|---:|---:|
| 10007 | 91.47% | 503.0 W | 502.9 W | 837/16,974 | 524.1 W | 64/1,397 |
| 10040 | 91.39% | 501.2 W | 501.5 W | 784/16,927 | 534.8 W | 58/1,284 |

Power from energy counters and direct sensor readings can differ on short phases. Joint counts readings with 100% GPU activity and at least 630 W of direct power on the same GPU. Whole-window readings include collective waits. These observations cover 24 updates on eight GPUs and do not measure Tensor Core utilization.

| Job | Sampler active ms | Sampler idle ms | Overall active ms | Overall idle ms |
|---|---:|---:|---:|---:|
| 10007 | 566.75 | 198.63 | 8541.56 | 796.11 |
| 10040 | 519.08 | 190.99 | 8548.44 | 805.06 |

These estimates multiply mean wall time per GPU per update by the sampled activity or inactivity fraction. Sampler time is part of the overall time. Idle periods can overlap useful work on other ranks.

Positive values below mean less time in the second job. The two substitutions replace only the named spans on matching ranks and reselect the last arrival, holding other work fixed first in the control, then in the trial. These are estimates. Rows overlap.

| Intervals | Included spans | Mean ms/GPU saved | Control offsets ms | Trial offsets ms |
|---:|---|---:|---:|---:|
| 23 | Sampling only | 54.90 | 87.45 | 77.82 |
| 23 | Sampling, preparation and downstream work | 45.45 | 28.28 | 38.90 |
| 23 | All work outside gradient synchronization | 17.04 | -12.22 | -16.54 |
| 21 | Sampling only | 57.00 | 86.16 | 75.35 |
| 21 | Sampling, preparation and downstream work | 46.67 | 20.61 | 32.01 |
| 21 | All work outside gradient synchronization | 10.08 | -32.13 | -36.69 |

## Time between successive gradient synchronizations

Last arrival to last arrival includes the previous synchronization. Last exit to last exit includes the current synchronization, including the final one at update 244. The latest rank can change at either boundary. Both measurements include unrelated work. The 21-interval sensitivity omits intervals ending at 240 and 241 due to the recorded sync tail in 10007.

| Intervals | Boundary | Control ms | Trial ms | Saved | Faster |
|---:|---|---:|---:|---:|---:|
| 23 | Last arrival | 9409.70 | 9426.05 | **-16.34 ms** | 16/23 |
| 23 | Last exit | 9409.75 | 9425.35 | **-15.60 ms** | 15/23 |
| 21 | Last arrival | 9385.99 | 9422.85 | **-36.86 ms** | 14/21 |
| 21 | Last exit | 9386.14 | 9422.08 | **-35.93 ms** | 14/21 |

Preparation and downstream work include the exclusive transfer, trunk input, parent rollout, sampler, auxiliary heads, alignment and indexing intervals. The host and CUDA clocks cover 24 updates on eight ranks. Check the exit delay for work carried into the next phase. Only a clean matched pair can establish a training gain.

## Sensitivity of the sampler estimate

At the [9981 training rate](index-adds-768-pair.json) of 9.36565 s/update, a 1% throughput gain requires **92.73 ms** saved per update. Use sampling, preparation and downstream work together. The range below removes one more interval at a time and covers both choices of rank offsets. It measures sensitivity to individual intervals and other work on each rank.

| Intervals | Lower estimate ms | Upper estimate ms | Omit one more, ms |
|---:|---:|---:|---:|
| 23 | 28.28 | 38.90 | 20.35 to 79.60 |
| 21 | 20.61 | 32.01 | 11.51 to 76.44 |

## Where GPU time changed

Each row covers a disjoint share of board time. Values show control → trial. The last column shifts the activity sensor by one sampling period in either direction on the same covered intervals. Bounds allow different shifts in the two jobs. Positive values mean less idle time in the trial.

| Phase | ms/GPU | Active % | Counter W | Joint | Idle ms | Idle ms saved, shifted |
|---|---:|---:|---:|---:|---:|---:|
| Sampler | 765.4 → 710.1 | 74.0 → 73.1 | 347 → 350 | 64/1397 → 58/1284 | 198.6 → 191.0 | -65.5 to +80.8 |
| Preparation and downstream work | 316.3 → 325.4 | 68.6 → 65.6 | 418 → 406 | 3/568 → 6/581 | 99.2 → 112.1 | -53.5 to +25.7 |
| PairFormer | 1785.5 → 1782.4 | 96.1 → 96.5 | 626 → 624 | 670/3247 → 633/3222 | 70.0 → 61.6 | -53.6 to +72.2 |
| Backward | 4660.5 → 4662.7 | 99.0 → 98.8 | 562 → 561 | 15/8463 → 10/8431 | 48.5 → 56.4 | -28.1 to +13.4 |
| Gradient synchronization | 618.7 → 652.3 | 87.0 → 88.0 | 146 → 145 | 0/1136 → 0/1192 | 80.6 → 78.0 | -9.0 to +13.0 |
| Other work | 1191.3 → 1220.7 | 74.9 → 74.9 | 398 → 397 | 85/2163 → 77/2217 | 299.2 → 306.1 | -43.5 to +29.5 |
