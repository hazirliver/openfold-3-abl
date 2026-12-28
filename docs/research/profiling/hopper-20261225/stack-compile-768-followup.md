# Where ranks lose time before gradient synchronization

Job 9333 on 1×8 H100s. The first and last local arrivals were 1,290.9 ms apart on average. The last rank arrived 693.7 ms after the local mean. Each of the 24 node-update windows starts at the previous gradient sync exit, or the opening clock anchor for update 221. Carry is the starting offset within the host. All times in ms.

| Phase | Last rank | All ranks | Last − mean | Last − first | Median cap |
|---|---:|---:|---:|---:|---:|
| `wait` | 391.8 | 214.2 | +177.6 | +308.3 | 164.3 |
| `backward` | 5,082.0 | 4,905.6 | +176.5 | +320.9 | 190.2 |
| `pairformer_stack` | 1,897.8 | 1,770.1 | +127.7 | +168.2 | 91.9 |
| `unassigned` | 468.3 | 383.9 | +84.3 | +248.1 | 69.4 |
| `loss` | 82.7 | 46.3 | +36.4 | +55.4 | 43.1 |
| `ema` | 145.7 | 117.8 | +27.9 | +36.7 | 7.8 |
| `sample_diffusion` | 768.1 | 745.8 | +22.3 | +34.8 | 27.8 |
| `transfer` | 36.6 | 24.6 | +12.0 | +25.0 | 11.3 |
| `_train_diffusion` | 349.3 | 338.2 | +11.1 | +58.8 | 32.4 |
| `run_trunk` | 51.0 | 43.1 | +7.9 | +15.8 | 7.4 |
| `msa_module` | 234.4 | 229.4 | +5.0 | +13.1 | 1.3 |
| `clip_and_accumulate` | 97.2 | 95.3 | +1.9 | +1.2 | 4.1 |
| `adam` | 51.0 | 49.5 | +1.5 | +1.5 | 2.6 |
| `carry` | 7.6 | 6.5 | +1.0 | +1.6 | 1.9 |
| `template` | 243.2 | 242.5 | +0.7 | +1.6 | 0.7 |
| `reset_accumulator` | 17.6 | 17.6 | +0.0 | +0.1 | 0.3 |
| `_rollout` | 0.1 | 0.1 | -0.0 | -0.0 | 0.0 |
| `aux_heads` | 189.2 | 189.2 | -0.1 | -0.2 | 0.1 |

The signed columns sum to the measured gaps before rounding. Last and first refer to sync entry on each update. The median cap is a sensitivity test. Reduce only above-median costs of that phase to its local median, hold everything else fixed and recompute the last arrival. The slowest rank can change. Avoid adding these scenarios or treating them as measured speedups.

The last local rank had the greatest compiled input height in 13/24 windows and the greatest input wait in 10/24. After subtracting each host and update mean, the correlation between height and arrival time was 0.849. Input size can affect several phases. This association does not identify a single cause.

## Why energy and direct power can disagree

Estimate direct power from energy counter differences over candidate windows. Fit on ranks 0–3 at updates 221–232. Test on later updates, the other ranks, and both. Every model uses the same eligible timestamps within a split. Positive end lag places the end of the window before the reading. Negative lag uses future counter values. Errors are root mean square in watts.

| Window | Width ms | End lag ms | Fit | Later | Other ranks | Both |
|---|---:|---:|---:|---:|---:|---:|
| trailing 100ms | 100 | 0 | 175.2 | 171.9 | 172.2 | 168.2 |
| trailing 1s | 1000 | 0 | 24.6 | 24.7 | 24.0 | 23.8 |
| centered 1s | 1000 | -500 | 106.1 | 105.6 | 106.2 | 104.8 |
| fit lag 100ms | 100 | 500 | 109.4 | 106.1 | 105.8 | 103.2 |
| fit trailing | 1000 | 0 | 24.6 | 24.7 | 24.0 | 23.8 |
| fit both | 1100 | -50 | 22.6 | 23.3 | 22.1 | 22.4 |

Sample counts in table order are 4,505, 4,604, 4,502, 4,601. Readings overlap in time. Quantized counters complicate the shortest windows. Treat the fit as an empirical check on lag. It does not establish a sensor specification. The original phase estimates remain unchanged.

[Phase totals](stack-compile-768-phases.md) · [Anonymous aggregates](stack-compile-768-followup.json)
