# Where ranks lose time before gradient synchronization

Job 9334 on 2×4 H100s. The first and last local arrivals were 884.2 ms apart on average. The last rank arrived 457.0 ms after the local mean. Each of the 48 node-update windows starts at the previous gradient sync exit, or the opening clock anchor for update 221. Carry is the starting offset within the host. All times in ms.

| Phase | Last rank | All ranks | Last − mean | Last − first | Median cap |
|---|---:|---:|---:|---:|---:|
| `backward` | 5,037.8 | 4,906.6 | +131.2 | +244.0 | 147.0 |
| `wait` | 302.3 | 200.1 | +102.2 | +193.8 | 107.7 |
| `unassigned` | 447.2 | 372.5 | +74.8 | +181.4 | 89.6 |
| `pairformer_stack` | 1,835.3 | 1,771.2 | +64.1 | +100.8 | 37.7 |
| `loss` | 70.5 | 45.6 | +24.8 | +41.7 | 30.9 |
| `_train_diffusion` | 355.0 | 336.9 | +18.1 | +43.2 | 39.9 |
| `ema` | 124.6 | 113.7 | +10.8 | +20.6 | 10.3 |
| `transfer` | 32.7 | 23.8 | +9.0 | +18.2 | 9.7 |
| `sample_diffusion` | 725.1 | 717.1 | +8.0 | +15.2 | 12.4 |
| `run_trunk` | 48.9 | 42.8 | +6.1 | +12.2 | 6.9 |
| `msa_module` | 234.0 | 229.5 | +4.5 | +9.2 | 1.9 |
| `clip_and_accumulate` | 94.3 | 92.2 | +2.1 | +1.7 | 4.4 |
| `adam` | 48.1 | 47.2 | +0.9 | +1.5 | 2.0 |
| `template` | 242.4 | 242.1 | +0.3 | +0.9 | 0.5 |
| `carry` | 1.8 | 1.8 | +0.1 | -0.1 | 0.8 |
| `reset_accumulator` | 16.7 | 16.6 | +0.1 | +0.1 | 0.2 |
| `_rollout` | 0.1 | 0.1 | -0.0 | -0.0 | 0.0 |
| `aux_heads` | 189.1 | 189.1 | -0.0 | -0.2 | 0.1 |

The signed columns sum to the measured gaps before rounding. Last and first refer to sync entry on each update. The median cap is a sensitivity test. Reduce only above-median costs of that phase to its local median, hold everything else fixed and recompute the last arrival. The slowest rank can change. Avoid adding these scenarios or treating them as measured speedups.

The last local rank had the greatest compiled input height in 33/48 windows and the greatest input wait in 28/48. After subtracting each host and update mean, the correlation between height and arrival time was 0.856. Input size can affect several phases. This association does not identify a single cause.

## Why energy and direct power can disagree

Estimate direct power from energy counter differences over candidate windows. Fit on ranks 0–3 at updates 221–232. Test on later updates, the other ranks, and both. Every model uses the same eligible timestamps within a split. Positive end lag places the end of the window before the reading. Negative lag uses future counter values. Errors are root mean square in watts.

| Window | Width ms | End lag ms | Fit | Later | Other ranks | Both |
|---|---:|---:|---:|---:|---:|---:|
| trailing 100ms | 100 | 0 | 169.3 | 170.0 | 171.3 | 171.9 |
| trailing 1s | 1000 | 0 | 24.4 | 24.4 | 24.5 | 24.5 |
| centered 1s | 1000 | -500 | 103.9 | 105.0 | 105.0 | 106.5 |
| fit lag 100ms | 100 | 500 | 104.6 | 105.8 | 105.2 | 106.2 |
| fit trailing | 1000 | 0 | 24.4 | 24.4 | 24.5 | 24.5 |
| fit both | 1100 | -50 | 22.9 | 23.0 | 22.9 | 22.7 |

Sample counts in table order are 4,473, 4,565, 4,479, 4,567. Readings overlap in time. Quantized counters complicate the shortest windows. Treat the fit as an empirical check on lag. It does not establish a sensor specification. The original phase estimates remain unchanged.

[Phase totals](stack-compile-768-phases-2x4.md) · [Anonymous aggregates](stack-compile-768-followup-2x4.json)
