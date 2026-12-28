# H100 activity and optimizer batching with indexing and fusion

[Compiled 10042 → batched 10041](index-optimizer-seed43-768-pair.json) compares the same eight H100s with seed 43 and depth-eight delivery. Batched ran first. The 200 updates matched 1,600 rank draws. Power and timing cover the final 180 updates. Batching changed GPU activity by +0.36 percentage points and mean power by +11.0 W/GPU. Positive time savings favor batching. Over [12 matched blocks](index-optimizer-seed43-768-pair-blocks.json), 12 favored batching. Throughput based on the slowest cumulative rank changed by +2.93% (9.5263 → 9.2553 s/update).

| Recycles | Wins | Saved ms | Min ms | p50 s | p95 s | GPU active % | Counter W/GPU | kJ/update | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 162/180 | +271.0 | +250.9 | 9.687 → 9.390 | 11.164 → 11.086 | 91.70 → 92.06 | 505.6 → 516.6 | 38.53 → 38.25 | 75.7 → 76.1 | 5.4 → 5.0 |
| 0 | 45/49 | +305.1 | +279.1 | 8.075 → 7.763 | 8.840 → 8.691 | 89.19 → 90.77 | 481.9 → 497.4 | 31.16 → 30.95 | 70.2 → 72.0 | 0.1 → 0.4 |
| 1 | 36/39 | +323.2 | +267.7 | 9.100 → 8.755 | 10.061 → 9.485 | 91.05 → 92.25 | 497.0 → 505.1 | 36.30 → 35.59 | 72.8 → 76.6 | 3.1 → 2.8 |
| 2 | 36/39 | +279.7 | +260.1 | 9.970 → 9.615 | 10.518 → 10.219 | 92.11 → 92.40 | 510.0 → 521.5 | 40.53 → 40.27 | 76.0 → 77.3 | 6.2 → 7.0 |
| 3 | 45/53 | +194.6 | +153.6 | 10.851 → 10.585 | 11.531 → 11.693 | 93.55 → 92.59 | 524.3 → 533.3 | 45.51 → 45.47 | 81.1 → 77.7 | 10.2 → 8.2 |

[Samples](index-optimizer-seed43-768-power.json) cover updates 221–400. Mean rank time includes an estimated 790.6 → 734.7 ms idle and 8735.5 → 8520.4 ms active per update. Counter watts divide energy by board time. Energy per update covers all eight GPUs, yielding 0.11832 → 0.11919 valid tokens/J.

Mean counter power as a fraction of the 700 W limit was 72.2% → 73.8%. Sampled power peaked at 656.7 → 656.6 W. Of 1,440 board updates per arm, 0 → 0 averaged at least 630 W.

Wins and savings use mean rank time. Min gives the smallest mean saving after omitting two adjacent blocks at a time. Percentiles use the slowest rank each update. Activity includes collective waits. Full counts samples with 100% activity. The final column also requires 90% of the 700 W limit in the same sample. Two-second polling can miss short peaks.
