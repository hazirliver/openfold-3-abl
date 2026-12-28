# H100 activity by training phase at 768 tokens

Job 9349 ran on 1×8 H100s with a 700 W limit. All 352 draws and 11,264 compiled calls in the 44-update prefix matched job 9310. Updates 221–244 contribute 192 rank-updates. The trainer averaged 9.9001 s per update vs 10.2130 s over the same reference prefix (-3.06% time). Different boards, timing events and a final device drain can change that comparison. Use the clean runs for speed claims.

The monitor sampled every 104.9 ms on average across rank medians. Maximum gap 195.7 ms. Maximum end-to-end drift 1.95 ms. Largest calibration half-width 0.01 ms.

Maximum allocated and reserved memory was 43.13 and 45.73 GiB at 201, 49.08 and 50.46 GiB through 244. The monitor’s largest device reading across the full probe was 53.09 GiB. These measurements leave free memory at each collective unresolved.

## Background receipt of worker batches

The worker produces batches in the original order. The receiver thread reconstructs CPU tensors while the trainer runs. Ready counts deliveries already reconstructed at the request. Wait measures the trainer’s CPU handoff. It can overlap device work. A negative offset means ready early.

| Window | Unpinned tensors | Ready batches | Mean ms | Median ms | P95 ms | Max ms | Median ready − request ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| warmup | 94,178 | 152/160 | 212.342 | 0.057 | 43.154 | 8244.526 | -78718.2 |
| timed | 109,534 | 192/192 | 0.138 | 0.134 | 0.177 | 0.409 | -72091.0 |

Maximum sampled open descriptors 6,101. Smallest finite limit 1048576. Minimum sampled free shared memory 1430.47 GiB. Highest recorded trainer RSS 13.98 GiB. Snapshots can miss transient pressure.

Both profiles cover updates 221–244. Compare the stream wait below with the CPU handoff above separately. Sync includes waiting for other ranks. Use clean repeats to measure sustained performance.

| Metric | [9333](stack-compile-768-phases.md) | Receiver 9349 |
|---|---:|---:|
| `total` ms | 10,262.6 | 9,900.1 |
| `wait` ms | 214.2 | 0.1 |
| `pairformer_stack` ms | 1,770.1 | 1,774.0 |
| `backward` ms | 4,905.6 | 4,906.2 |
| `_sync_and_average_grads` ms | 844.2 | 694.7 |
| Activity % | 89.5 | 91.1 |
| Energy W | 490.6 | 503.7 |
| ≥1 s at ≥630 W by both measures | 76/1864 | 74/1794 |

## Time and power

Each current-stream interval goes to its innermost phase. These intervals include submission gaps, waits and work overlapping other streams. Times are rank means. Activity is the monitor’s time-weighted GPU reading. The two power estimates use cumulative energy and direct readings. The range shifts the energy measurement by one sampling period in either direction, with common coverage. It measures sensitivity and leaves sensor lag unresolved.

| Phase | ms/update | Time | Activity | Energy W | Direct W | Shifted W | Full activity and ≥630 W | Both ≥630 W for ≥1 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `All` | 9,900.1 | 100.0% | 91.1% | 504 | 504 | 504 | 1,805/17,914 | 74/1794 |
| `backward` | 4,906.2 | 49.6% | 99.0% | 566 | 555 | 563–568 | 532/8,862 | 23/772 |
| `pairformer_stack` | 1,774.0 | 17.9% | 96.7% | 637 | 530 | 627–637 | 988/3,213 | 0/9 |
| `sample_diffusion` | 753.7 | 7.6% | 75.0% | 357 | 540 | 342–400 | 106/1,372 | — |
| `_sync_and_average_grads` | 694.7 | 7.0% | 89.0% | 150 | 342 | 150–161 | 0/1,261 | 0/35 |
| `unassigned` | 366.8 | 3.7% | 69.9% | 235 | 348 | 234–337 | 1/664 | — |
| `_train_diffusion` | 325.7 | 3.3% | 70.3% | 524 | 364 | 402–569 | 0/580 | — |
| `template` | 242.6 | 2.5% | 76.4% | 495 | 437 | 441–570 | 79/440 | — |
| `msa_module` | 229.4 | 2.3% | 81.9% | 571 | 453 | 495–627 | 89/420 | — |
| `aux_heads` | 197.7 | 2.0% | 68.4% | 452 | 406 | 355–452 | 0/359 | — |
| `ema` | 120.9 | 1.2% | 40.3% | 167 | 228 | 167–174 | 0/219 | — |
| `clip_and_accumulate` | 101.3 | 1.0% | 92.7% | 315 | 561 | 172–486 | 6/180 | — |
| `adam` | 53.3 | 0.5% | 70.9% | 169 | 269 | 169–179 | 0/103 | — |
| `loss` | 47.1 | 0.5% | 95.2% | 548 | 414 | 451–633 | 0/90 | — |
| `run_trunk` | 43.0 | 0.4% | 55.6% | 321 | 302 | 281–500 | 4/71 | — |
| `transfer` | 24.9 | 0.3% | 38.5% | 161 | 206 | 161–287 | 0/49 | — |
| `reset_accumulator` | 18.5 | 0.2% | 63.6% | 176 | 259 | 169–176 | 0/31 | — |
| `_rollout` | 0.1 | 0.0% | 71.8% | 386 | 459 | 386–486 | 0/0 | — |
| `wait` | 0.1 | 0.0% | 39.5% | 159 | 214 | 159–276 | 0/0 | — |

The last column counts disjoint intervals of at least one second wholly inside a span where both power averages clear 630 W. A dash means no such window fit. The full-run count allows intervals across phase boundaries. Short phases can inherit readings from their neighbors. Avoid using their power to rank kernels.

## Gradient synchronization

Each column averages 24 updates on one machine. The common interval starts when the last rank enters and ends when the first leaves, floored at zero. The wrapper includes local work. The clocks describe overlapping activity. Each host uses its own clock. On two hosts, even the shortest local interval can include a wait on remote ranks.

| Timeline | Arrival spread ms | Mean duration ms | Shortest ms | Common ms | Last entry to last exit ms | Exit spread ms |
|---|---:|---:|---:|---:|---:|---:|
| host 0 | 1013.21 | 694.53 | 150.19 | 146.26 | 173.34 | 27.08 |
| stream 0 | 1013.21 | 694.70 | 150.34 | 146.41 | 173.55 | 27.14 |

## Why the one-second check matters

In the independent [sustained calibration](shape-power.md) on one H100, adjacent increments can reverse the power classification. Rebinning the same samples in groups of four intervals gives this sensitivity check. Direct readings and energy counters have slightly different timestamp pairs.

| Operation | Mean interval ms | Energy ≥630 W | Direct ≥630 W | Median absolute gap W |
|---|---:|---:|---:|---:|
| Matrix | 251 | 72/144 | 144/144 | 135.9 |
| Add | 250 | 24/48 | 0/48 | 109.1 |
| Matrix | 1002 | 36/36 | 36/36 | 1.7 |
| Add | 1002 | 0/12 | 0/12 | 0.3 |

[Anonymous phase data](stack-compile-768-phases-receiver.json) · [Calibration](shape-sustain.json)
