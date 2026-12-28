# Large delays around the H3 sampler comparison

For each of 23 intervals ending at updates 222–244, compare each named phase on each rank with its fastest time at that position across four profiles. Count excesses strictly above the cutoff. For synchronization count exits later than the cutoff after the final arrival. Track unassigned time separately because ranks may wait for one another.

| Reference | Cutoff ms | 9718 | 9723 | 10007 | 10040 | Twice per rank |
|---|---:|---:|---:|---:|---:|---:|
| Fastest | 400 | 16 | 16 | 16 | 16 | 32/32 |
| Fastest | 500 | 16 | 16 | 16 | 16 | 32/32 |
| Fastest | 600 | 16 | 16 | 16 | 16 | 32/32 |
| Second fastest | 400 | 16 | 15 | 15 | 15 | 29/32 |
| Second fastest | 500 | 16 | 15 | 15 | 15 | 29/32 |
| Second fastest | 600 | 16 | 15 | 15 | 15 | 29/32 |

Second fastest drops the shortest phase time at each position. At 500 ms with the fastest reference, the intervals between flags on the same rank in the same job were 13 updates for 18 pairs, 14 updates for 12 pairs, 15 updates for 2 pairs. The profiles differ in indexing, additions and sampler execution. A long phase does not identify a slow kernel or the cause of a host delay.

| Job | 222–233 | 234–244 | PairFormer | Sampler | Other |
|---|---|---|---:|---:|---:|
| [9718](index-phase-windows-9718.json) | 226×6, 227×1, 228×1 | 239×3, 240×4, 242×1 | 6 | 3 | 7 |
| [9723](index-phase-windows-9723.json) | 225×1, 226×2, 227×4, 228×1 | 239×2, 240×4, 241×2 | 7 | 1 | 8 |
| [10007](index-phase-windows-10007.json) | 225×1, 227×7 | 238×1, 240×3, 241×2, 242×2 | 11 | 1 | 4 |
| [10040](sampler-768-clock.json) | 226×3, 227×4, 228×1 | 239×2, 240×3, 241×3 | 10 | 0 | 6 |

Entries show update × flag count. Positive savings below favor 10040 over 10007. Each endpoint independently selects the last rank. The largest phase difference compares that trial arrival rank to the same rank in 10007. It need not equal the wall time change.

| Update | Last arrival rank | Arrival saved ms | Exit saved ms | Largest phase difference, ms |
|---:|---|---:|---:|---|
| 225 | 4 → 1 | +392.0 | +368.4 | `sample_diffusion` +40.4 |
| 226 | 0 → 2 | -447.1 | -458.8 | `pairformer_stack` -805.2 |
| 227 | 6 → 5 | -573.7 | -562.7 | `unassigned` -905.3 |
| 228 | 7 → 7 | -841.4 | -845.7 | `run_trunk` -930.8 |
| 238 | 4 → 7 | +456.1 | +456.1 | `sample_diffusion` +82.8 |
| 239 | 1 → 1 | -731.2 | -738.6 | `pairformer_stack` -765.6 |
| 240 | 0 → 0 | +82.6 | +816.4 | `sample_diffusion` +165.1 |
| 241 | 7 → 5 | +315.6 | -420.7 | `_train_diffusion` -818.4 |
| 242 | 7 → 2 | +144.9 | +161.9 | `sample_diffusion` +95.8 |

## Sensitivity to interval selection

The [13.5-update cadence](trainer-cadence-768.md) uses a phase of 6.29 updates from 221, fitted to steps 221–310 of [9981](index-adds-768-power.json). Steps strictly within two updates of a peak are marked. The shifted window moves the peaks half a cycle.

Separate [observer 9956](trainer-gc-768.md) measured 16 full Python collections averaging 822.9 ms of overlap. Only its affected step numbers are used below. No collection time has been subtracted from any job. The four clocks have no collection observer.

| Intervals | Count | Flags | Arrival saved ms | Exit saved ms | Faster exits |
|---|---:|---:|---:|---:|---:|
| All | 23 | 64 | -16.34 | -15.60 | 15/23 |
| Near peaks | 8 | 61 | -251.52 | -251.26 | 3/8 |
| Near shifted peaks | 5 | 0 | +88.38 | +92.15 | 4/5 |
| Outside peaks | 15 | 3 | +109.09 | +110.08 | 12/15 |
| Outside flagged updates | 14 | 0 | +59.03 | +61.77 | 11/14 |
| Outside 9956 overlaps | 16 | 10 | -46.64 | -44.97 | 11/16 |

These exclusions change the mix of updates. Keep the full comparison for decisions. The [sampler report](sampler-768-clock.md) also accounts for preparation, following work and rank changes.

## Unassigned time over 500 ms above the reference

| Job | Step | Ranks | Extra ms per rank | Adjacent rank and phase |
|---:|---:|---|---:|---|
| 9718 | 227 | 4, 5, 6, 7 | 777–794 | 3 `ema` at 227 |
| 9718 | 228 | 6, 7 | 855–876 | 5 `ema` at 228 |
| 9718 | 240 | 1, 2, 3, 4, 5, 6, 7 | 875–913 | 0 `ema` at 240 |
| 9723 | 226 | 5, 6, 7 | 749–762 | 4 `ema` at 226 |
| 10007 | 241 | 4, 5, 6, 7 | 725–762 | 3 `sync exit` at 240 |
| 10007 | 242 | 6, 7 | 891–907 | 5 `ema` at 242 |
| 10040 | 227 | 1, 2, 3, 4, 5, 6, 7 | 889–935 | 0 `adam` at 227 |

In 7/7 groups the ranks through rank 7 form a continuous sequence with a flag on the preceding rank number, counting the prior sync exit for work after synchronization. This is consistent with a shared delay. Only a trace of host calls and dependencies could establish how it spread.

A separate [rank 0 trace from job 9359](stack-step-collectives.json) shows one NCCL broadcast issued between EMA and the input wait in each of five windows, plus six all-reduces during gradient synchronization. The broadcasts took 107–108 µs each on that GPU (0.539 ms total). This shows where ranks could wait for each other. It cannot tell us how long other ranks waited in the four profiles above.
