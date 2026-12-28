# H100 activity with batched indexing and ordered FP32 additions

[Original 9980 → fused 9981](index-adds-768-pair.json), seed 42, standard optimizer, 768 tokens. [Board data](index-adds-768-power.json) cover updates 221–400 on eight H100s per arm. Throughput uses the slowest cumulative rank and changed by +3.48%.

| Recycles | Wins | Saved ms | Min ms | p50 s | p95 s | GPU active % | Counter W/GPU | kJ/update | Full % | Full and ≥630 W % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 164/180 | +326.1 | +312.8 | 9.691 → 9.454 | 11.430 → 11.103 | 91.66 → 91.58 | 513.2 → 510.7 | 39.79 → 38.27 | 75.7 → 75.0 | 10.8 → 11.6 |
| 0 | 45/49 | +318.2 | +304.8 | 8.289 → 7.914 | 9.077 → 8.805 | 89.55 → 90.22 | 495.6 → 488.8 | 32.96 → 31.27 | 70.7 → 72.8 | 2.7 → 2.9 |
| 1 | 43/48 | +277.1 | +221.9 | 9.308 → 9.036 | 10.383 → 10.085 | 91.33 → 91.05 | 506.6 → 504.5 | 37.87 → 36.60 | 74.3 → 73.9 | 8.8 → 9.8 |
| 2 | 38/43 | +380.7 | +352.2 | 10.133 → 9.827 | 11.304 → 10.669 | 91.52 → 91.59 | 518.1 → 517.8 | 42.56 → 40.96 | 75.9 → 73.7 | 13.0 → 13.7 |
| 3 | 38/40 | +335.8 | +314.4 | 11.165 → 10.849 | 11.572 → 11.328 | 94.05 → 93.31 | 530.8 → 529.9 | 47.46 → 45.95 | 81.6 → 79.5 | 18.1 → 19.0 |

Wins and savings compare mean rank time on matched updates. Min gives the smallest mean saving after omitting each pair of adjacent [15-update blocks](index-adds-768-pair-blocks.json). Percentiles use the slowest rank on each update.

Activity is time weighted and includes collective waits. Counter watts divide energy by board time. Energy per update covers all eight GPUs. Full counts samples at 100% activity. The final column also requires at least 90% of the 700 W limit in the same sample. Two-second sampling can miss short peaks.
