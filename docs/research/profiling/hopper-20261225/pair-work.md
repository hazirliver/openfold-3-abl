## Nominal pair-block matrix work · updates 221–400

| Suite | Arm | Crop | GPUs | Seed | s/update | TFLOP/GPU/update | TFLOP/s/GPU | Total TFLOP/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1x8 | candidate-1 | 384 | 8 | 42 | 7.5431 | 63.45 | 8.41 | 67.30 |
| 1x8 | turbo-1 | 384 | 8 | 42 | 7.2224 | 63.45 | 8.79 | 70.29 |
| 1x8 | turbomul-1 | 384 | 8 | 42 | 7.6416 | 63.45 | 8.30 | 66.43 |
| 1x8 | turboatt-1 | 384 | 8 | 42 | 7.3182 | 63.45 | 8.67 | 69.37 |
| 1x8 | cueq-1 | 384 | 8 | 42 | 7.1643 | 63.45 | 8.86 | 70.86 |
| 1x8 | triton-1 | 384 | 8 | 42 | 7.4000 | 63.45 | 8.57 | 68.60 |
| 1x8 | native-1 | 384 | 8 | 42 | 8.0115 | 63.45 | 7.92 | 63.36 |
| 2x8 | candidate-1 | 384 | 16 | 42 | 8.0083 | 63.45 | 7.92 | 126.78 |
| 2x8 | native-1 | 384 | 16 | 42 | 8.4028 | 63.45 | 7.55 | 120.82 |
| bias-copy-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 11.4499 | 343.93 | 30.04 | 240.30 |
| bias-copy-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 11.5993 | 343.93 | 29.65 | 237.21 |
| bias-copy-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5725 | 343.93 | 11.25 | 90.00 |
| bias-sdpa-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 11.1806 | 343.93 | 30.76 | 246.09 |
| bias-sdpa-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 11.5490 | 343.93 | 29.78 | 238.24 |
| bias-sdpa-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5588 | 343.93 | 11.25 | 90.04 |
| grad-loop-prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 5.0471 | 63.45 | 12.57 | 100.58 |
| grad-loop-prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 5.1203 | 63.45 | 12.39 | 99.14 |
| grad-loop-prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 6.7888 | 63.45 | 9.35 | 74.77 |
| grad-runs-prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 5.0336 | 63.45 | 12.61 | 100.85 |
| grad-runs-prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 5.1565 | 63.45 | 12.31 | 98.44 |
| grad-runs-prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 6.7797 | 63.45 | 9.36 | 74.87 |
| graph-loop-readinto-prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 4.5531 | 63.45 | 13.94 | 111.49 |
| graph-loop-readinto-prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 4.7657 | 63.45 | 13.31 | 106.52 |
| graph-loop-readinto-prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 6.7701 | 63.45 | 9.37 | 74.98 |
| graph-loop-readinto-prefetch-8-2x8 | candidate-1 | 384 | 16 | 42 | 4.7159 | 63.45 | 13.46 | 215.29 |
| graph-loop-readinto-prefetch-8-2x8 | cueq-1 | 384 | 16 | 42 | 4.9494 | 63.45 | 12.82 | 205.13 |
| graph-loop-readinto-prefetch-8-2x8 | native-1 | 384 | 16 | 42 | 6.8605 | 63.45 | 9.25 | 147.99 |
| hybrid-attn-prefetch-8-1x8-384 | candidate-1 | 384 | 8 | 42 | 5.1129 | 63.45 | 12.41 | 99.29 |
| hybrid-attn-prefetch-8-1x8-384 | turbo-1 | 384 | 8 | 42 | 5.1198 | 63.45 | 12.39 | 99.15 |
| hybrid-attn-prefetch-8-1x8-384 | cueq-1 | 384 | 8 | 42 | 5.2096 | 63.45 | 12.18 | 97.44 |
| hybrid-attn-prefetch-8-1x8-384 | native-1 | 384 | 8 | 42 | 6.8620 | 63.45 | 9.25 | 73.98 |
| hybrid-attn-prefetch-8-1x8-640 | candidate-1 | 640 | 8 | 42 | 8.5046 | 217.98 | 25.63 | 205.05 |
| hybrid-attn-prefetch-8-1x8-640 | turbo-1 | 640 | 8 | 42 | 8.9770 | 217.98 | 24.28 | 194.25 |
| hybrid-attn-prefetch-8-1x8-640 | cueq-1 | 640 | 8 | 42 | 9.2674 | 217.98 | 23.52 | 188.17 |
| hybrid-attn-prefetch-8-1x8-640 | native-1 | 640 | 8 | 42 | 19.5486 | 217.98 | 11.15 | 89.21 |
| hybrid-attn-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 11.5536 | 343.93 | 29.77 | 238.14 |
| hybrid-attn-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 12.3767 | 343.93 | 27.79 | 222.31 |
| hybrid-attn-prefetch-8-1x8-768 | cueq-1 | 768 | 8 | 42 | 12.8238 | 343.93 | 26.82 | 214.56 |
| hybrid-attn-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5485 | 343.93 | 11.26 | 90.07 |
| hybrid-attn-prefetch-8-2x8-640 | candidate-1 | 640 | 16 | 43 | 8.8970 | 223.73 | 25.15 | 402.35 |
| hybrid-attn-prefetch-8-2x8-640 | turbo-1 | 640 | 16 | 43 | 9.3535 | 223.73 | 23.92 | 382.71 |
| hybrid-attn-prefetch-8-2x8-640 | cueq-1 | 640 | 16 | 43 | 9.6954 | 223.73 | 23.08 | 369.22 |
| hybrid-attn-prefetch-8-2x8-640 | native-1 | 640 | 16 | 43 | 20.2059 | 223.73 | 11.07 | 177.16 |
| loss-compile-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 12.2510 | 343.93 | 28.07 | 224.59 |
| loss-compile-prefetch-8-1x8-768 | cueq-1 | 768 | 8 | 42 | 12.8832 | 343.93 | 26.70 | 213.57 |
| loss-compile-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5794 | 343.93 | 11.25 | 89.98 |
| loss-reuse-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 12.6362 | 343.93 | 27.22 | 217.74 |
| loss-reuse-prefetch-8-1x8-768 | cueq-1 | 768 | 8 | 42 | 12.8334 | 343.93 | 26.80 | 214.39 |
| loss-reuse-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5252 | 343.93 | 11.27 | 90.14 |
| msa-readinto-prefetch-8-1x8-repeat | candidate-1 | 384 | 8 | 42 | 4.8529 | 63.45 | 13.08 | 104.60 |
| msa-readinto-prefetch-8-1x8-repeat | cueq-1 | 384 | 8 | 42 | 5.2201 | 63.45 | 12.16 | 97.25 |
| msa-readinto-prefetch-8-1x8-repeat | native-1 | 384 | 8 | 42 | 6.8149 | 63.45 | 9.31 | 74.49 |
| msa-readinto-prefetch-8-1x8-repeat | native-2 | 384 | 8 | 42 | 6.8388 | 63.45 | 9.28 | 74.23 |
| msa-readinto-prefetch-8-1x8-repeat | cueq-2 | 384 | 8 | 42 | 5.1693 | 63.45 | 12.28 | 98.20 |
| msa-readinto-prefetch-8-1x8-repeat | candidate-2 | 384 | 8 | 42 | 4.8779 | 63.45 | 13.01 | 104.07 |
| msa-readinto-prefetch-8-1x8-repeat | candidate-3 | 384 | 8 | 42 | 4.8605 | 63.45 | 13.06 | 104.44 |
| msa-readinto-prefetch-8-1x8-repeat | cueq-3 | 384 | 8 | 42 | 5.2492 | 63.45 | 12.09 | 96.71 |
| msa-readinto-prefetch-8-1x8-repeat | native-3 | 384 | 8 | 42 | 6.8486 | 63.45 | 9.27 | 74.12 |
| msa-readinto-prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 4.8625 | 63.45 | 13.05 | 104.40 |
| msa-readinto-prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 5.1493 | 63.45 | 12.32 | 98.58 |
| msa-readinto-prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 6.8232 | 63.45 | 9.30 | 74.40 |
| msa-readinto-prefetch-8-2x8 | candidate-1 | 384 | 16 | 42 | 4.9499 | 63.45 | 12.82 | 205.11 |
| msa-readinto-prefetch-8-2x8 | cueq-1 | 384 | 16 | 42 | 5.1979 | 63.45 | 12.21 | 195.32 |
| msa-readinto-prefetch-8-2x8 | native-1 | 384 | 16 | 42 | 6.9077 | 63.45 | 9.19 | 146.98 |
| packed-qkv-1x8 | candidate-1 | 384 | 8 | 42 | 7.0124 | 63.45 | 9.05 | 72.39 |
| packed-qkv-1x8 | turbo-1 | 384 | 8 | 42 | 7.0228 | 63.45 | 9.04 | 72.28 |
| packed-qkv-1x8 | native-1 | 384 | 8 | 42 | 7.8658 | 63.45 | 8.07 | 64.54 |
| pair-bf16-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 10.9564 | 343.93 | 31.39 | 251.13 |
| pair-bf16-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 11.5544 | 343.93 | 29.77 | 238.13 |
| pair-bf16-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5373 | 343.93 | 11.26 | 90.10 |
| pair-grad-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 10.7673 | 343.93 | 31.94 | 255.53 |
| pair-grad-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 11.5472 | 343.93 | 29.78 | 238.28 |
| pair-grad-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5365 | 343.93 | 11.26 | 90.10 |
| pair-norm-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 11.2094 | 343.93 | 30.68 | 245.46 |
| pair-norm-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 11.5708 | 343.93 | 29.72 | 237.79 |
| pair-norm-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5774 | 343.93 | 11.25 | 89.98 |
| prefetch-4-2x4 | candidate-1 | 384 | 8 | 42 | 5.5579 | 63.45 | 11.42 | 91.34 |
| prefetch-4-2x4 | cueq-1 | 384 | 8 | 42 | 6.8947 | 63.45 | 9.20 | 73.63 |
| prefetch-4-2x4 | native-1 | 384 | 8 | 42 | 7.6105 | 63.45 | 8.34 | 66.70 |
| prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 5.1723 | 63.45 | 12.27 | 98.14 |
| prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 7.1751 | 63.45 | 8.84 | 70.75 |
| prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 7.9796 | 63.45 | 7.95 | 63.62 |
| prefetch-8-2x8-seed43 | candidate-1 | 384 | 16 | 43 | 5.8237 | 65.13 | 11.18 | 178.93 |
| prefetch-8-2x8-seed43 | cueq-1 | 384 | 16 | 43 | 7.9044 | 65.13 | 8.24 | 131.83 |
| prefetch-8-2x8-seed43 | native-1 | 384 | 16 | 43 | 8.5363 | 65.13 | 7.63 | 122.07 |
| prefetch-8-2x8 | candidate-1 | 384 | 16 | 42 | 5.1877 | 63.45 | 12.23 | 195.70 |
| prefetch-8-2x8 | cueq-1 | 384 | 16 | 42 | 7.5745 | 63.45 | 8.38 | 134.04 |
| prefetch-8-2x8 | native-1 | 384 | 16 | 42 | 8.2727 | 63.45 | 7.67 | 122.72 |
| rollout-graph-1x8 | candidate-1 | 384 | 8 | 42 | 7.0661 | 63.45 | 8.98 | 71.84 |
| rollout-graph-1x8 | cueq-1 | 384 | 8 | 42 | 7.2049 | 63.45 | 8.81 | 70.46 |
| rollout-graph-1x8 | native-1 | 384 | 8 | 42 | 7.9814 | 63.45 | 7.95 | 63.60 |
| rollout-graph-prefetch-8-1x8 | candidate-1 | 384 | 8 | 42 | 5.0198 | 63.45 | 12.64 | 101.13 |
| rollout-graph-prefetch-8-1x8 | cueq-1 | 384 | 8 | 42 | 5.0748 | 63.45 | 12.50 | 100.03 |
| rollout-graph-prefetch-8-1x8 | native-1 | 384 | 8 | 42 | 6.8327 | 63.45 | 9.29 | 74.29 |
| stack-compile-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 10.1608 | 343.93 | 33.85 | 270.79 |
| stack-compile-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 10.7633 | 343.93 | 31.95 | 255.63 |
| stack-compile-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5327 | 343.93 | 11.26 | 90.11 |
| stack-loop-prefetch-8-1x8-768 | candidate-1 | 768 | 8 | 42 | 9.9627 | 343.93 | 34.52 | 276.17 |
| stack-loop-prefetch-8-1x8-768 | turbo-1 | 768 | 8 | 42 | 10.1837 | 343.93 | 33.77 | 270.18 |
| stack-loop-prefetch-8-1x8-768 | native-1 | 768 | 8 | 42 | 30.5780 | 343.93 | 11.25 | 89.98 |

The denominator is end-to-end wall time over updates 221–400, including waits.
The numerator uses padded crop lengths and counts a multiply-add twice. It
includes both triangle orientations, projections, gates and the pair transition.
It excludes checkpoint replay, implementation-specific work, scalar operations,
single and MSA tracks, outer-product mean, diffusion, losses and optimization.
This is a partial model workload. It cannot measure executed FLOPs, Tensor Core
utilization, or how much of a padded crop contributed to the loss.

Only arms with their own verified recycle fingerprint are reported. The older
scaling suites retain the native summary only.
