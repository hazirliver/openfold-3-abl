# H100 activity with concurrent compilation at 768 tokens

[Original 10058 → tiles 10057](tpf-overlap-768-pair.json) compares the installed operators with both custom operators on eight H100s. Tiles ran first with training seed 42. Updates 221–400 exclude startup and warmup. Timed throughput changed by +2.78% over [12 matched blocks](tpf-overlap-768-pair-blocks.json). GPU activity changed by +0.21 percentage points and mean power by -3.6 W/GPU (71.1% → 70.6% of the 700 W limit).

| Recycles | Wins | Mean rank s/update | Saved ms | GPU active % | W/GPU | 100% active, % | 100% active and ≥630 W, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 163/180 | 9.936 → 9.667 | +269.1 | 91.40 → 91.61 | 497.9 → 494.3 | 75.4 → 75.9 | 4.73 → 3.29 |
| 0 | 44/49 | 8.551 → 8.369 | +182.0 | 89.03 → 90.33 | 480.8 → 475.9 | 69.1 → 73.0 | 0.06 → 0.00 |
| 1 | 41/48 | 9.623 → 9.396 | +227.2 | 91.79 → 90.35 | 490.2 → 489.5 | 76.8 → 72.4 | 3.22 → 1.93 |
| 2 | 41/43 | 10.499 → 10.126 | +373.0 | 91.74 → 92.46 | 504.2 → 502.1 | 76.2 → 77.4 | 6.33 → 4.60 |
| 3 | 37/40 | 11.402 → 11.088 | +314.1 | 92.87 → 93.25 | 515.1 → 508.6 | 78.7 → 80.8 | 8.95 → 6.49 |

Wins count updates with lower mean rank time. Throughput uses the slowest cumulative rank. Activity includes collective waits. [Board measurements](tpf-overlap-768-power.json) weight activity by time and divide counter energy by GPU seconds for watts. The last two columns give shares of samples. Both conditions must hold in the same sample for the last column. Roughly two-second polling can miss brief peaks. This window cannot measure the cost of compiling at startup.
