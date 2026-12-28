# H100 activity by training phase at 768 tokens

Job 9333 ran on 1×8 H100s with a 700 W limit. All 352 draws and 11,264 compiled calls in the 44-update prefix matched job 9310. Updates 221–244 contribute 192 rank-updates. The trainer averaged 10.2626 s per update vs 10.2130 s over the same reference prefix (+0.49% time). Different boards, timing events and a final device drain can change that comparison. Use the clean runs for speed claims.

The monitor sampled every 104.8 ms on average across rank medians. Maximum gap 195.0 ms. Maximum end-to-end drift 1.98 ms. Largest calibration half-width 0.01 ms.

Maximum allocated and reserved memory was 43.13 and 45.73 GiB at 201, 49.08 and 50.46 GiB through 244. The monitor’s largest device reading across the full probe was 53.09 GiB. These measurements leave free memory at each collective unresolved.

## Time and power

Each current-stream interval goes to its innermost phase. These intervals include submission gaps, waits and work overlapping other streams. Times are rank means. Activity is the monitor’s time-weighted GPU reading. The two power estimates use cumulative energy and direct readings. The range shifts the energy measurement by one sampling period in either direction, with common coverage. It measures sensitivity and leaves sensor lag unresolved.

| Phase | ms/update | Time | Activity | Energy W | Direct W | Shifted W | Full activity and ≥630 W | Both ≥630 W for ≥1 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `All` | 10,262.6 | 100.0% | 89.5% | 491 | 491 | 491 | 1,795/18,601 | 76/1864 |
| `backward` | 4,905.6 | 47.8% | 99.0% | 566 | 555 | 563–568 | 563/8,864 | 19/772 |
| `pairformer_stack` | 1,770.1 | 17.2% | 96.7% | 636 | 528 | 625–636 | 957/3,210 | 0/8 |
| `_sync_and_average_grads` | 844.2 | 8.2% | 91.5% | 147 | 312 | 147–157 | 0/1,550 | 0/59 |
| `sample_diffusion` | 745.8 | 7.3% | 75.6% | 363 | 542 | 345–408 | 96/1,353 | — |
| `unassigned` | 386.1 | 3.8% | 70.7% | 229 | 336 | 223–329 | 0/704 | 0/1 |
| `_train_diffusion` | 338.2 | 3.3% | 66.0% | 507 | 361 | 393–555 | 0/618 | 0/1 |
| `template` | 242.5 | 2.4% | 65.5% | 493 | 427 | 437–569 | 77/439 | — |
| `msa_module` | 229.4 | 2.2% | 74.8% | 570 | 446 | 495–642 | 90/409 | — |
| `wait` | 214.2 | 2.1% | 30.9% | 145 | 186 | 145–158 | 0/395 | — |
| `aux_heads` | 189.2 | 1.8% | 71.6% | 470 | 415 | 360–470 | 0/349 | — |
| `ema` | 117.8 | 1.1% | 41.5% | 169 | 221 | 152–174 | 0/215 | — |
| `clip_and_accumulate` | 95.3 | 0.9% | 95.3% | 334 | 569 | 180–516 | 6/175 | — |
| `adam` | 51.6 | 0.5% | 74.6% | 167 | 252 | 166–183 | 0/86 | — |
| `loss` | 46.3 | 0.5% | 94.2% | 545 | 412 | 466–634 | 0/76 | — |
| `run_trunk` | 43.1 | 0.4% | 38.1% | 318 | 281 | 268–491 | 6/84 | — |
| `transfer` | 24.6 | 0.2% | 18.7% | 144 | 173 | 144–277 | 0/44 | — |
| `reset_accumulator` | 18.4 | 0.2% | 66.6% | 173 | 246 | 169–176 | 0/30 | — |
| `_rollout` | 0.1 | 0.0% | 71.8% | 389 | 458 | 377–487 | 0/0 | — |

The last column counts disjoint intervals of at least one second wholly inside a span where both power averages clear 630 W. A dash means no such window fit. The full-run count allows intervals across phase boundaries. Short phases can inherit readings from their neighbors. Avoid using their power to rank kernels.

## Gradient synchronization

Each column averages 24 updates on one machine. The common interval starts when the last rank enters and ends when the first leaves, floored at zero. The wrapper includes local work. The clocks describe overlapping activity. Each host uses its own clock. On two hosts, even the shortest local interval can include a wait on remote ranks.

| Timeline | Arrival spread ms | Mean duration ms | Shortest ms | Common ms | Last entry to last exit ms | Exit spread ms |
|---|---:|---:|---:|---:|---:|---:|
| host 0 | 1290.91 | 844.04 | 150.82 | 144.52 | 156.41 | 11.89 |
| stream 0 | 1290.92 | 844.22 | 150.98 | 144.66 | 156.62 | 11.96 |

## Why the one-second check matters

In the independent [sustained calibration](shape-power.md) on one H100, adjacent increments can reverse the power classification. Rebinning the same samples in groups of four intervals gives this sensitivity check. Direct readings and energy counters have slightly different timestamp pairs.

| Operation | Mean interval ms | Energy ≥630 W | Direct ≥630 W | Median absolute gap W |
|---|---:|---:|---:|---:|
| Matrix | 251 | 72/144 | 144/144 | 135.9 |
| Add | 250 | 24/48 | 0/48 | 109.1 |
| Matrix | 1002 | 36/36 | 36/36 | 1.7 |
| Add | 1002 | 0/12 | 0/12 | 0.3 |

[Anonymous phase data](stack-compile-768-phases.json) · [Calibration](shape-sustain.json)
