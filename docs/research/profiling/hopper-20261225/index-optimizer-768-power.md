# H100 activity and optimizer batching with indexing and fusion

[Compiled 10012 → batched 10013](index-optimizer-768-pair.json) ran in that order on the same eight H100s with seed 42 and depth-eight delivery. Over [12 matched blocks](index-optimizer-768-pair-blocks.json), 12 favored batching. Throughput based on the slowest cumulative rank changed by +2.67% (9.3931 → 9.1491 s/update).

| Recycles | Wins | Saved ms | Min ms | p50 s | p95 s | GPU active % | Counter W/GPU | kJ/update | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 159/180 | +243.9 | +231.4 | 9.457 → 9.142 | 11.217 → 10.934 | 91.87 → 92.81 | 503.8 → 513.9 | 37.86 → 37.61 | 75.7 → 77.5 | 5.1 → 5.7 |
| 0 | 42/49 | +203.2 | +171.5 | 7.945 → 7.735 | 8.747 → 8.843 | 90.30 → 91.64 | 487.4 → 495.8 | 31.15 → 30.89 | 71.7 → 75.8 | 0.1 → 0.5 |
| 1 | 43/48 | +277.8 | +243.7 | 9.027 → 8.806 | 10.152 → 9.348 | 91.54 → 92.36 | 498.6 → 509.5 | 36.13 → 35.79 | 75.3 → 75.9 | 3.5 → 4.1 |
| 2 | 37/43 | +167.1 | +128.0 | 9.836 → 9.622 | 10.398 → 10.501 | 92.14 → 93.22 | 511.4 → 517.8 | 40.41 → 40.22 | 75.0 → 78.4 | 6.4 → 6.8 |
| 3 | 37/40 | +335.6 | +292.7 | 11.029 → 10.624 | 11.637 → 11.455 | 93.35 → 93.92 | 516.2 → 530.6 | 45.39 → 45.23 | 80.6 → 79.6 | 10.0 → 10.6 |

[Samples](index-optimizer-768-power.json) cover updates 221–400. Mean rank time includes an estimated 763.3 → 657.4 ms idle and 8629.7 → 8491.7 ms active per update. Counter watts divide energy by board time. Energy per update covers all eight GPUs, yielding 0.11901 → 0.11978 valid tokens/J.

Mean counter power as a fraction of the 700 W limit was 72.0% → 73.4%. Sampled power peaked at 661.1 → 659.9 W. Of 1,440 board updates per arm, 0 → 0 averaged at least 630 W.

Wins and savings use mean rank time. Min gives the smallest mean saving after omitting two adjacent blocks at a time. Percentiles use the slowest rank each update. Activity includes collective waits. Full counts samples with 100% activity. The final column also requires 90% of the 700 W limit in the same sample. Two-second polling can miss short peaks.
