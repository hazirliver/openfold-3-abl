# Memory · Which tensors set the high-water mark?

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

Rank 2 reached 59.74 GiB during backward on update 244 at 768 tokens. Allocation stacks implicate the smooth lDDT loss and retained residuals. The peak does not by itself establish a bandwidth bottleneck.

![Reconstructed peak](../figures/memory.svg)

| Run | Tokens | Rank | Window | Allocated GiB | Reserved GiB | Sampled used GiB | Max °C |
|---|---:|---:|---|---:|---:|---:|---:|
| [L01](../results/L01.md) | 768 | 0 | 235–237 | 59.74 | 61.72 | 63.88 | 74 |
| [L02](../results/L02.md) | 384 | 0 | 235–237 | 24.20 | 24.99 | 27.15 | 67 |
| [L03](../results/L03.md) | 768 | 2 | 244–244 | 59.74 | 61.72 | 63.88 | 74 |
| [L04](../results/L04.md) | 640 | 2 | 244–244 | 43.15 | 44.63 | 46.79 | 71 |

The first two columns of memory numbers are maxima across ranks through the diagnostic stop. The two-second device samples can miss a short spike. Rank 0 snapshots after 237 missed the largest allocation. We used the per-rank high-water marks to select the next snapshot.

## Comparing the same draw and GPU

| Crop | Reconstructed GiB | Smooth lDDT sites, at least GiB | Residual add site GiB |
|---|---:|---:|---:|
| 640 | 33.83 | 0.00 | 6.12 |
| 768 | 59.74 | 22.36 | 8.75 |

The source attribution includes only the top 20 sites, making grouped totals lower bounds. In `openfold3/core/loss/diffusion.py:387–426`, the distance loss constructs atom-by-atom differences, distances, thresholds, sigmoid outputs and masks. The same pair shape can exist in several live allocations. The largest temporary can overlap other live tensors in backward. The peak also depends on valid atom count, padding, checkpoint recomputation and the particular draw. Allocation site sums are not projected savings.

An exact chunking test would preserve masks, reductions, loss weights and gradients. Repeat the same step and then the complete window, rejecting any result with changed objective or unacceptable numerical drift. No chunking or training change was made.

See [clean measurements](controls.md), [bandwidth counters](ncu.md) and [GPU utilization](utilization.md). Rebuild with `python3 scripts/openbind/profiling/memory_report.py`. Private snapshots remain on the cluster.
