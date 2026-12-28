# H100 activity by training phase at 768 tokens

Job 9334 ran on 2×4 H100s with a 700 W limit. All 352 draws and 11,264 compiled calls in the 44-update prefix matched job 9310. Updates 221–244 contribute 192 rank-updates. The trainer averaged 10.1487 s per update vs 10.2130 s over the same reference prefix (-0.63% time). Different boards, timing events and a final device drain can change that comparison. Use the clean runs for speed claims.

The monitor sampled every 104.8 ms on average across rank medians. Maximum gap 177.4 ms. Maximum end-to-end drift 2.08 ms. Largest calibration half-width 0.02 ms.

Maximum allocated and reserved memory was 43.13 and 45.73 GiB at 201, 49.08 and 50.46 GiB through 244. The monitor’s largest device reading across the full probe was 53.32 GiB. These measurements leave free memory at each collective unresolved.

## Time and power

Each current-stream interval goes to its innermost phase. These intervals include submission gaps, waits and work overlapping other streams. Times are rank means. Activity is the monitor’s time-weighted GPU reading. The two power estimates use cumulative energy and direct readings. The range shifts the energy measurement by one sampling period in either direction, with common coverage. It measures sensitivity and leaves sensor lag unresolved.

| Phase | ms/update | Time | Activity | Energy W | Direct W | Shifted W | Full activity and ≥630 W | Both ≥630 W for ≥1 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `All` | 10,148.7 | 100.0% | 90.2% | 489 | 489 | 489 | 1,272/18,471 | 36/1844 |
| `backward` | 4,906.6 | 48.3% | 99.1% | 561 | 550 | 558–563 | 179/8,908 | 4/773 |
| `pairformer_stack` | 1,771.2 | 17.5% | 96.6% | 630 | 522 | 619–630 | 873/3,223 | 0/8 |
| `_sync_and_average_grads` | 796.7 | 7.9% | 91.1% | 142 | 314 | 142–154 | 0/1,470 | 0/56 |
| `sample_diffusion` | 717.1 | 7.1% | 77.8% | 365 | 541 | 352–407 | 80/1,303 | — |
| `unassigned` | 374.7 | 3.7% | 73.0% | 222 | 337 | 217–324 | 0/691 | — |
| `_train_diffusion` | 336.9 | 3.3% | 68.6% | 504 | 363 | 388–552 | 0/605 | 0/2 |
| `template` | 242.1 | 2.4% | 65.4% | 486 | 423 | 437–565 | 64/445 | — |
| `msa_module` | 229.5 | 2.3% | 74.4% | 566 | 441 | 488–619 | 71/420 | — |
| `wait` | 200.1 | 2.0% | 32.2% | 139 | 187 | 139–157 | 0/372 | — |
| `aux_heads` | 189.1 | 1.9% | 73.9% | 476 | 425 | 376–476 | 0/347 | — |
| `ema` | 113.7 | 1.1% | 44.9% | 166 | 222 | 147–169 | 0/204 | — |
| `clip_and_accumulate` | 92.2 | 0.9% | 95.4% | 324 | 561 | 166–512 | 1/165 | — |
| `adam` | 49.3 | 0.5% | 77.0% | 164 | 256 | 164–181 | 0/83 | — |
| `loss` | 45.6 | 0.4% | 95.7% | 548 | 413 | 453–631 | 0/87 | — |
| `run_trunk` | 42.8 | 0.4% | 38.8% | 311 | 278 | 265–487 | 4/76 | — |
| `transfer` | 23.8 | 0.2% | 22.6% | 138 | 170 | 138–273 | 0/38 | — |
| `reset_accumulator` | 17.3 | 0.2% | 70.9% | 167 | 248 | 167–173 | 0/33 | — |
| `_rollout` | 0.1 | 0.0% | 74.1% | 402 | 467 | 388–490 | 0/1 | — |

The last column counts disjoint intervals of at least one second wholly inside a span where both power averages clear 630 W. A dash means no such window fit. The full-run count allows intervals across phase boundaries. Short phases can inherit readings from their neighbors. Avoid using their power to rank kernels.

## Gradient synchronization

Each column averages 24 updates on one machine. The common interval starts when the last rank enters and ends when the first leaves, floored at zero. The wrapper includes local work. The clocks describe overlapping activity. Each host uses its own clock. On two hosts, even the shortest local interval can include a wait on remote ranks.

| Timeline | Arrival spread ms | Mean duration ms | Shortest ms | Common ms | Last entry to last exit ms | Exit spread ms |
|---|---:|---:|---:|---:|---:|---:|
| host 0 | 930.75 | 777.64 | 311.04 | 309.26 | 312.78 | 3.52 |
| stream 0 | 930.75 | 777.80 | 311.19 | 309.43 | 312.95 | 3.52 |
| host 1 | 837.59 | 815.38 | 368.13 | 366.51 | 370.14 | 3.63 |
| stream 1 | 837.59 | 815.54 | 368.28 | 366.67 | 370.30 | 3.63 |

## Why the one-second check matters

In the independent [sustained calibration](shape-power.md) on one H100, adjacent increments can reverse the power classification. Rebinning the same samples in groups of four intervals gives this sensitivity check. Direct readings and energy counters have slightly different timestamp pairs.

| Operation | Mean interval ms | Energy ≥630 W | Direct ≥630 W | Median absolute gap W |
|---|---:|---:|---:|---:|
| Matrix | 251 | 72/144 | 144/144 | 135.9 |
| Add | 250 | 24/48 | 0/48 | 109.1 |
| Matrix | 1002 | 36/36 | 36/36 | 1.7 |
| Add | 1002 | 0/12 | 0/12 | 0.3 |

[Anonymous phase data](stack-compile-768-phases-2x4.json) · [Calibration](shape-sustain.json)
