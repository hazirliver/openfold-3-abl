# Where ranks lose time before gradient synchronization

Job 9349 on 1×8 H100s. The first and last local arrivals were 1,013.2 ms apart on average. The last rank arrived 541.8 ms after the local mean. Each of the 24 node-update windows starts at the previous gradient sync exit, or the opening clock anchor for update 221. Carry is the starting offset within the host. All times in ms.

| Phase | Last rank | All ranks | Last − mean | Last − first | Median cap |
|---|---:|---:|---:|---:|---:|
| `backward` | 5,111.3 | 4,906.2 | +205.2 | +349.9 | 209.7 |
| `unassigned` | 492.5 | 364.4 | +128.0 | +267.1 | 113.9 |
| `_train_diffusion` | 382.4 | 325.7 | +56.6 | +90.1 | 39.9 |
| `loss` | 88.6 | 47.1 | +41.5 | +61.1 | 48.1 |
| `pairformer_stack` | 1,808.7 | 1,774.0 | +34.7 | +80.1 | 19.8 |
| `clip_and_accumulate` | 128.4 | 101.3 | +27.1 | +35.9 | 20.5 |
| `sample_diffusion` | 780.5 | 753.7 | +26.8 | +52.8 | 30.7 |
| `transfer` | 38.8 | 24.9 | +13.9 | +27.7 | 12.8 |
| `run_trunk` | 51.6 | 43.0 | +8.7 | +17.8 | 8.0 |
| `carry` | 12.7 | 7.0 | +5.7 | +5.2 | 8.5 |
| `msa_module` | 234.4 | 229.4 | +5.0 | +18.3 | 1.4 |
| `adam` | 54.0 | 51.1 | +2.9 | +3.7 | 4.0 |
| `template` | 243.4 | 242.6 | +0.8 | +1.5 | 0.9 |
| `reset_accumulator` | 18.0 | 17.7 | +0.3 | +0.6 | 0.6 |
| `wait` | 0.1 | 0.1 | -0.0 | -0.0 | 0.0 |
| `_rollout` | 0.1 | 0.1 | -0.0 | -0.0 | 0.0 |
| `ema` | 114.1 | 120.9 | -6.8 | +1.7 | 5.2 |
| `aux_heads` | 189.2 | 197.7 | -8.6 | -0.4 | 0.0 |

The signed columns sum to the measured gaps before rounding. Last and first refer to sync entry on each update. The median cap is a sensitivity test. Reduce only above-median costs of that phase to its local median, hold everything else fixed and recompute the last arrival. The slowest rank can change. Avoid adding these scenarios or treating them as measured speedups.

The last local rank had the greatest compiled input height in 17/24 windows and the greatest input wait in 0/24. After subtracting each host and update mean, the correlation between height and arrival time was 0.813. Input size can affect several phases. This association does not identify a single cause.

## Why energy and direct power can disagree

Estimate direct power from energy counter differences over candidate windows. Fit on ranks 0–3 at updates 221–232. Test on later updates, the other ranks, and both. Every model uses the same eligible timestamps within a split. Positive end lag places the end of the window before the reading. Negative lag uses future counter values. Errors are root mean square in watts.

| Window | Width ms | End lag ms | Fit | Later | Other ranks | Both |
|---|---:|---:|---:|---:|---:|---:|
| trailing 100ms | 100 | 0 | 175.3 | 175.9 | 172.0 | 173.2 |
| trailing 1s | 1000 | 0 | 25.0 | 24.7 | 24.7 | 23.9 |
| centered 1s | 1000 | -500 | 104.0 | 104.3 | 106.3 | 105.8 |
| fit lag 100ms | 100 | 500 | 110.0 | 110.0 | 104.0 | 106.1 |
| fit trailing | 1000 | 0 | 25.0 | 24.7 | 24.7 | 23.9 |
| fit both | 1100 | -50 | 23.4 | 23.4 | 23.0 | 22.2 |

Sample counts in table order are 4,380, 4,387, 4,377, 4,381. Readings overlap in time. Quantized counters complicate the shortest windows. Treat the fit as an empirical check on lag. It does not establish a sensor specification. The original phase estimates remain unchanged.

[Phase totals](stack-compile-768-phases-receiver.md) · [Anonymous aggregates](stack-compile-768-followup-receiver.json)
