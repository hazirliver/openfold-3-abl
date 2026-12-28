# Where the 384-token run spends time

Jobs 9594 and 9595, control then retention. Each uses 8 H100s, depth 12, background delivery and scheduled collections. Each has 1,440 calibrated rank updates across steps 221–400. Use clean jobs for throughput. These runs include clock and sensor overhead.

## Exclusive stream time

Milliseconds per rank update include submission gaps. Positive savings favor retention. Activity and power cover the whole board, including work on other streams.

| Phase | Control ms | Retained ms | Saved ms | Active % C / R | Counter W C / R |
|---|---:|---:|---:|---:|---:|
| `backward` | 1610.09 | 1533.00 | +77.09 | 93.8 / 93.5 | 493 / 491 |
| `pairformer_stack` | 699.44 | 692.43 | +7.01 | 78.3 / 77.6 | 448 / 447 |
| `sample_diffusion` | 383.27 | 387.06 | -3.79 | 67.0 / 68.9 | 286 / 291 |
| `_sync_and_average_grads` | 330.76 | 350.09 | -19.33 | 84.6 / 85.0 | 136 / 135 |
| `post_rollout` | 135.15 | 136.31 | -1.16 | 66.6 / 66.3 | 246 / 245 |
| `unassigned` | 129.29 | 133.41 | -4.12 | 73.3 / 72.1 | 188 / 185 |
| `_train_diffusion` | 107.77 | 108.22 | -0.45 | 60.4 / 59.7 | 343 / 348 |
| `template` | 103.51 | 104.71 | -1.20 | 72.5 / 71.8 | 381 / 377 |
| `msa_module` | 84.52 | 84.66 | -0.15 | 71.6 / 70.9 | 407 / 403 |
| `loss` | 65.01 | 65.44 | -0.42 | 63.0 / 62.1 | 491 / 493 |
| `gc_collect` | 61.25 | 62.70 | -1.45 | 13.9 / 14.2 | 130 / 131 |
| `clip_and_accumulate` | 60.08 | 62.64 | -2.56 | 96.0 / 95.9 | 314 / 314 |
| `ema` | 53.53 | 53.73 | -0.20 | 63.3 / 61.5 | 174 / 173 |
| `adam` | 52.32 | 55.39 | -3.08 | 83.8 / 84.0 | 169 / 167 |
| `aux_embedding` | 29.95 | 30.07 | -0.13 | 67.7 / 67.0 | 290 / 288 |
| `run_trunk` | 28.75 | 29.45 | -0.69 | 51.8 / 50.5 | 239 / 236 |
| `transfer` | 13.33 | 13.45 | -0.11 | 51.7 / 49.3 | 163 / 162 |
| `wait` | 3.39 | 6.28 | -2.88 | 19.6 / 12.1 | 139 / 135 |
| `aux_heads` | 2.76 | 2.76 | -0.00 | 67.7 / 67.0 | 290 / 288 |
| `reset_accumulator` | 1.77 | 1.80 | -0.04 | 81.7 / 81.9 | 180 / 180 |
| `_rollout` | 0.17 | 0.11 | +0.05 | 66.6 / 67.3 | 363 / 376 |
| Total | 3956.10 | 3913.71 | +42.39 | 81.2 / 80.6 | 386 / 381 |

## Control

Mean activity 81.2% and 386 W per GPU at a 700 W limit. 0 of 53,873 samples read 100% active and at least 630 W. Both power sources averaged at least 630 W over 0 of 5,398 nonoverlapping intervals lasting at least a second.

Median sample periods ranged from 104.5 to 105.5 ms. Maximum absolute clock drift 5.53 ms. A scheduled collection averaged 693.4 ms. The final double collection took 1318.7 ms.

Gradient sync entries spanned 519.3 ms on average. The latest rank arrived 297.6 ms after the mean. All ranks shared 32.3 ms inside the wrapper. This includes local work.

| Phase | Last − mean, ms | Saving if cost halved, ms | Saving at median cap, ms |
|---|---:|---:|---:|
| `backward` | +129.36 | 868.00 | 135.07 |
| `pairformer_stack` | +22.19 | 358.16 | 29.55 |
| `sample_diffusion` | +17.51 | 200.31 | 21.78 |
| `post_rollout` | +38.29 | 86.40 | 32.65 |
| `unassigned` | +3.02 | 65.85 | 7.63 |
| `_train_diffusion` | +13.13 | 60.41 | 13.90 |
| `loss` | +42.12 | 53.36 | 47.05 |
| `template` | +1.94 | 52.63 | 3.78 |
| `msa_module` | +1.93 | 43.20 | 1.74 |
| `clip_and_accumulate` | +1.33 | 30.48 | 4.51 |
| `gc_collect` | +0.93 | 27.43 | 2.32 |
| `ema` | +1.35 | 27.39 | 3.17 |
| `adam` | -0.16 | 25.93 | 1.88 |
| `run_trunk` | +3.66 | 16.19 | 3.87 |
| `aux_embedding` | +0.34 | 15.14 | 1.07 |
| `wait` | +16.28 | 9.84 | 16.86 |
| `transfer` | +4.38 | 8.82 | 4.52 |
| `aux_heads` | +0.06 | 1.41 | 0.15 |
| `reset_accumulator` | +0.01 | 0.88 | 0.05 |
| `carry` | -0.07 | 0.47 | 0.41 |
| `_rollout` | +0.00 | 0.09 | 0.03 |

## Retention

Mean activity 80.6% and 381 W per GPU at a 700 W limit. 0 of 53,220 samples read 100% active and at least 630 W. Both power sources averaged at least 630 W over 0 of 5,338 nonoverlapping intervals lasting at least a second.

Median sample periods ranged from 104.5 to 105.5 ms. Maximum absolute clock drift 5.48 ms. A scheduled collection averaged 711.9 ms. The final double collection took 1319.8 ms.

Gradient sync entries spanned 543.4 ms on average. The latest rank arrived 315.4 ms after the mean. All ranks shared 33.6 ms inside the wrapper. This includes local work.

| Phase | Last − mean, ms | Saving if cost halved, ms | Saving at median cap, ms |
|---|---:|---:|---:|
| `backward` | +130.30 | 829.67 | 134.38 |
| `pairformer_stack` | +16.33 | 352.92 | 27.42 |
| `sample_diffusion` | +21.17 | 203.02 | 24.45 |
| `post_rollout` | +38.23 | 86.17 | 30.66 |
| `unassigned` | +8.19 | 69.25 | 10.43 |
| `_train_diffusion` | +12.87 | 60.54 | 13.90 |
| `template` | +1.28 | 52.94 | 3.35 |
| `loss` | +39.96 | 52.60 | 44.67 |
| `msa_module` | +1.07 | 42.86 | 1.24 |
| `clip_and_accumulate` | +3.59 | 32.73 | 6.23 |
| `adam` | +0.32 | 27.68 | 2.60 |
| `ema` | +0.93 | 27.32 | 3.08 |
| `gc_collect` | -2.18 | 26.59 | 0.59 |
| `wait` | +34.94 | 20.61 | 34.40 |
| `run_trunk` | +3.64 | 16.52 | 3.94 |
| `aux_embedding` | +0.36 | 15.21 | 1.10 |
| `transfer` | +4.55 | 8.97 | 4.60 |
| `aux_heads` | +0.05 | 1.41 | 0.13 |
| `reset_accumulator` | -0.00 | 0.90 | 0.04 |
| `carry` | -0.19 | 0.61 | 0.57 |
| `_rollout` | +0.01 | 0.06 | 0.10 |

Each sensitivity changes one phase and reselects the latest rank at every update. Other durations stay fixed. Do not add these hypothetical savings. The interval begins at the previous sync exit or first clock anchor and excludes work after the final sync. Power estimates for short spans are sensitive to alignment. Check the three one-period offsets in the JSON before interpreting them.
