# H100 activity with concurrent compilation at 768 tokens

[Original 10085 → tiles 10086](tpf-overlap-seed43-768-pair.json) compares the installed operators with both custom operators on eight H100s. The installed control ran first with training seed 43. Updates 221–400 exclude startup and warmup. Timed throughput changed by +2.86% over [12 matched blocks](tpf-overlap-seed43-768-pair-blocks.json). GPU activity changed by -0.42 percentage points and mean power by -3.4 W/GPU (71.4% → 70.9% of the 700 W limit).

| Recycles | Wins | Mean rank s/update | Saved ms | GPU active % | W/GPU | 100% active, % | 100% active and ≥630 W, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 164/180 | 10.077 → 9.793 | +283.9 | 91.72 → 91.30 | 499.5 → 496.2 | 75.9 → 76.0 | 5.26 → 3.76 |
| 0 | 44/49 | 8.586 → 8.398 | +188.0 | 90.44 → 91.16 | 477.6 → 475.2 | 71.3 → 74.6 | 0.00 → 0.06 |
| 1 | 37/39 | 9.607 → 9.314 | +293.0 | 91.23 → 89.35 | 490.8 → 490.9 | 76.5 → 71.1 | 2.88 → 1.85 |
| 2 | 34/39 | 10.506 → 10.188 | +317.8 | 92.46 → 91.62 | 504.0 → 500.7 | 78.1 → 77.8 | 6.57 → 4.75 |
| 3 | 49/53 | 11.484 → 11.143 | +340.9 | 92.41 → 92.39 | 517.1 → 511.0 | 77.4 → 78.8 | 9.40 → 6.86 |

Wins count updates with lower mean rank time. Throughput uses the slowest cumulative rank. Activity includes collective waits. [Board measurements](tpf-overlap-seed43-768-power.json) weight activity by time and divide counter energy by GPU seconds for watts. The last two columns give shares of samples. Both conditions must hold in the same sample for the last column. Roughly two-second polling can miss brief peaks. This window cannot measure the cost of compiling at startup.
