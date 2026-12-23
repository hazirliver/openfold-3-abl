# Clean controls on eight H100s

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

- **cuEq vs native throughput** changed by +11.63% at the median, with individual pairs spanning +11.22% to +12.11%.
- **cuEq vs triton throughput** changed by +2.94% at the median, with individual pairs spanning +2.63% to +4.09%.
- **768 vs 640 elapsed time** changed by +29.29% at the median, with individual pairs spanning +28.97% to +29.29%.

![Separate restarts](../figures/controls.svg)

Each 384-token group compares three independent restarts from the same full training state. The cuEq arm is shared between two comparisons in that group, so those comparisons are correlated. D–F reverse crop order in the middle pair. Each ratio uses ordered device identity checks. The launch number follows the placement letter. A group has one node and eight ranks. All paths use the same seed, training state, audit, optimizer, diffusion sample count and pinned Torch runtime. Crop changes use the corresponding CPU audit.

| Run | Backend | Crop | Window s | ms/update | Crops/s | Valid tokens/s | p50 / p95 s | Peak / reserved GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [A1](../results/A1.md) | cueq | 384 | 1246.90 | 6927.2 | 1.155 | 396.4 | 5.58 / 12.74 | 24.20 / 24.99 |
| [A2](../results/A2.md) | native | 384 | 1397.85 | 7765.8 | 1.030 | 353.6 | 7.38 / 12.80 | 24.18 / 25.11 |
| [A3](../results/A3.md) | triton | 384 | 1297.94 | 7210.8 | 1.109 | 380.8 | 6.10 / 12.57 | 24.18 / 25.11 |
| [B1](../results/B1.md) | native | 384 | 1377.21 | 7651.2 | 1.046 | 358.9 | 7.29 / 12.25 | 24.18 / 25.11 |
| [B2](../results/B2.md) | triton | 384 | 1270.85 | 7060.3 | 1.133 | 388.9 | 6.07 / 11.97 | 24.18 / 25.11 |
| [B3](../results/B3.md) | cueq | 384 | 1238.32 | 6879.5 | 1.163 | 399.2 | 5.56 / 12.60 | 24.20 / 24.99 |
| [C1](../results/C1.md) | triton | 384 | 1281.30 | 7118.3 | 1.124 | 385.8 | 6.15 / 12.64 | 24.18 / 25.11 |
| [C2](../results/C2.md) | cueq | 384 | 1244.69 | 6915.0 | 1.157 | 397.1 | 5.61 / 12.59 | 24.20 / 24.99 |
| [C3](../results/C3.md) | native | 384 | 1389.46 | 7719.2 | 1.036 | 355.7 | 7.36 / 12.12 | 24.18 / 25.11 |
| [D1](../results/D1.md) | cueq | 640 | 1815.51 | 10086.1 | 0.793 | 396.5 | 9.55 / 16.03 | 43.15 / 44.63 |
| [D2](../results/D2.md) | cueq | 768 | 2347.34 | 13040.8 | 0.613 | 345.5 | 13.07 / 15.65 | 59.74 / 61.72 |
| [E1](../results/E1.md) | cueq | 768 | 2328.52 | 12936.2 | 0.618 | 348.3 | 12.98 / 15.53 | 59.74 / 61.72 |
| [E2](../results/E2.md) | cueq | 640 | 1805.43 | 10030.1 | 0.798 | 398.7 | 9.55 / 15.47 | 43.15 / 44.63 |
| [F1](../results/F1.md) | cueq | 640 | 1805.15 | 10028.6 | 0.798 | 398.8 | 9.59 / 15.57 | 43.15 / 44.63 |
| [F2](../results/F2.md) | cueq | 768 | 2333.87 | 12966.0 | 0.617 | 347.5 | 12.99 / 15.54 | 59.74 / 61.72 |

The throughput denominator is the longest rank elapsed over 221–400 after warming 201–220. The p50 and p95 columns describe per-update maximum-rank host cadence. The rank maxima are never summed for throughput. Peaks are maximum PyTorch allocations and reservations across GPUs. Fresh scratch caches were used each restart. Filesystem caches and other tenants were uncontrolled.

## Paired results

| Pair | Numerator / denominator | Δ s | Δ ms/update | Ratio | Δ s by recycle 0 / 1 / 2 / 3 |
|---|---|---:|---:|---:|---|
| [A-native](../results/A-native.md) | A2 / A1 | 150.95 | 838.6 | 1.1211 | 11.94 / 23.52 / 44.39 / 71.10 |
| [A-triton](../results/A-triton.md) | A3 / A1 | 51.04 | 283.5 | 1.0409 | 1.33 / 7.59 / 9.88 / 32.24 |
| [B-native](../results/B-native.md) | B1 / B3 | 138.90 | 771.6 | 1.1122 | 8.23 / 15.53 / 47.71 / 67.42 |
| [B-triton](../results/B-triton.md) | B2 / B3 | 32.53 | 180.7 | 1.0263 | -5.85 / -0.14 / 9.52 / 28.99 |
| [C-native](../results/C-native.md) | C3 / C2 | 144.77 | 804.3 | 1.1163 | 12.81 / 11.14 / 54.18 / 66.64 |
| [C-triton](../results/C-triton.md) | C1 / C2 | 36.61 | 203.4 | 1.0294 | 3.19 / -5.51 / 13.95 / 24.98 |
| [D-768](../results/D-768.md) | D2 / D1 | 531.83 | 2954.6 | 1.2929 | 128.99 / 143.97 / 130.26 / 128.60 |
| [E-768](../results/E-768.md) | E1 / E2 | 523.09 | 2906.1 | 1.2897 | 124.87 / 139.81 / 129.90 / 128.50 |
| [F-768](../results/F-768.md) | F2 / F1 | 528.72 | 2937.3 | 1.2929 | 128.22 / 137.58 / 129.46 / 133.47 |

A ratio above one favors the denominator run for throughput. For the crop comparison the ratio gives the elapsed-time multiplier of 768 relative to 640. Ratios use 180 updates per run. The unit of replication is the complete pair, giving three observations for each comparison. The 95% percentile bootstrap interval for the median over all 27 ordered resamples equals the observed range with only three pairs. Treat that range as descriptive. The same seed, inputs and cluster limit generalization.

![Recycles](../figures/recycles.svg)

The four strata contain 49, 48, 43 and 40 observations per run. Subtract each rank’s own 220 boundary and take the maximum at every update. First differences telescope to the full duration but can contain adjacent work. A block with large savings does not identify a faster kernel.

[Machine-readable comparisons](../exports/comparisons.json) · [Nsight attribution](nsys.md) · [Input timeline](input.md)

Run `python3 scripts/openbind/profiling/panel.py` from the checkout to regenerate this report and individual notes.
