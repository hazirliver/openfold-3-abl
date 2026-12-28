# Can both Hopper kernels pay for startup on the faster 768-token runs?

These projections use the [indexed, fused, batched optimizer runs](index-optimizer-seeds-768.md) as the starting point. The kernel comparisons used the standard optimizer. No run here combines the two.

Assume the same milliseconds saved per timed update for 180 updates. Give the first 20 updates no credit. To gain 1% over the full job, the trial must finish within the baseline duration divided by 1.01. Budget is the extra time affordable outside the timed updates.

For the stress test, use the lowest saving after omitting any two adjacent 15-update blocks, then move the baseline down one second and the projected trial up one. This tests sensitivity to timing and clock resolution. It provides no statistical confidence bound.

| Seed | Kernel pair | Fast job · s | Saved ms | Low ms | Budget s | Stressed s | Release margin s | Install margin s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 42 | [9812 → 9811](tpf-dual-768-pair.json) | [10013](index-optimizer-768-pair.json) · 2151 | 219.48 | 200.79 | 18.21 | 12.85 | +0.67 | +8.91 |
| 43 | [9836 → 9837](tpf-dual-seed43-768-pair.json) | [10041](index-optimizer-seed43-768-pair.json) · 2185 | 280.03 | 266.04 | 28.77 | 24.26 | +11.23 | +19.47 |

The margins subtract the [five-update estimates](tpf-concurrent-768.md) of 17.543 s through release or 9.299 s through installation from the ordinary budget. These are alternative estimates of startup.

At 17.543 s, seeds 42 and 43 need 215.78 and 217.65 ms saved per timed update. The smaller stressed allowance is **12.85 s**.

## Concurrent compilation on the standard optimizer

[10058 → 10057](tpf-overlap-768-clock.md) saved 269.00 ms per timed update. Time outside updates 221–400 changed by +8.42 s, including warmup and postchecks. This is a net difference between runs. Do not add the startup estimates to it.

Transferring this saving to 10013 allows 27.12 s extra outside timing, or 23.36 s under stress. Holding the observed outside difference fixed gives margins of +18.70 and +14.94 s.

## What if the faster configuration saves less time?

Keep the observed change in time outside the steady window, including warmup. Transfer half or all of the measured milliseconds saved to the faster job on the same training seed. Both percentages project throughput for the entire allocation. The required saving per update targets a 1% gain. The last column uses the stressed allowance above with the observed change outside the steady window deducted once.

| Seed | Fast job | Saved ms | Outside s | Required ms | Half | All | Stressed margin s |
|---|---|---:|---:|---:|---:|---:|---:|
| [42](tpf-overlap-768-clock.md) | 10013 | 269.0 | +8.42 | 165.1 | +0.74% | +1.89% | +14.94 |
| [43](tpf-overlap-seed43-768-clock.md) | 10041 | 279.8 | -2.63 | 105.6 | +1.29% | +2.49% | +26.31 |

A faster optimizer can expose different input, communication or kernel costs. These projections require a direct comparison on the combined configuration.
