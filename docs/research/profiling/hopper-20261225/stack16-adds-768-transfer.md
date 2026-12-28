# Ordered FP32 additions at 768 tokens with the standard optimizer

Both arms use the compiled loss, background delivery at depth eight, unchanged indexing and the original optimizer. On eight H100s the original ran first. On sixteen H100s the fused trial ran first.

| Nodes × GPUs | Train seed | Original → fused | Saved ms | Timed gain | [Full job gain](scorecard-allocations.json) | p95 saved ms | Faster blocks | Min ms | Δ active pp | Δ W/GPU | Δ joint pp |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×8 | [42](stack-adds-768-quality.json) | [9518 → 9519](stack-adds-768-pair.json) | +339.5 | +3.54% | +2.91% | +268.2 | [12/12](stack-adds-768-pair-blocks.json) | +329.7 | −0.07 | −1.75 | +0.49 |
| 1×8 | [43](stack-seed43-plain-adds-768-quality.json) | [9939 → 9940](stack-seed43-plain-adds-768-pair.json) | +329.7 | +3.39% | +3.13% | +236.3 | [12/12](stack-seed43-plain-adds-768-pair-blocks.json) | +314.7 | −0.10 | −2.61 | +0.44 |
| 2×8 | [42](stack16-adds-768-quality.json) | [9955 → 9954](stack16-adds-768-pair.json) | +402.7 | +4.15% | +3.68% | +611.7 | [12/12](stack16-adds-768-pair-blocks.json) | +391.4 | −0.15 | +0.38 | +0.94 |

Timed gain uses valid tokens/s on updates 221–400. Full jobs include startup, warmup and checks. Min is the smallest saving per update after omitting two adjacent 15-update blocks. Power uses counters. Joint counts readings at 100% activity and ≥630 W on the same GPU. Both activity changes are percentage points.

## Eight to sixteen H100s on seed 42

| Path | Updates/s ratio | Valid tokens/s | Valid tokens/s per GPU | Per-GPU rate retained |
|---|---:|---:|---:|---:|
| Original | 0.982× | 454.0 → 886.1 | 56.75 → 55.38 | 97.59% |
| Fused | 0.988× | 470.1 → 922.9 | 58.76 → 57.68 | 98.16% |

Difference in savings per update, two nodes minus one, **+63.2 ms**. The global batch doubled. The parent, exact draw schedule, hardware and launch order differ. These ratios describe the measured configurations and cannot isolate network cost.

## Sensitivity to a concurrent job on another node

A 44-update observer (9956) shared storage during part of 9954. The [run log](../../hopper-plan.md#27-december--prospective-test-for-periodic-stalls) specifies the intervals below. Both arms retain the same draws. Each calculation reselects the slowest cumulative rank per arm. The primary comparison retains all 180 updates.

| Updates | Original s/update | Fused s/update | Saved ms | Throughput |
|---|---:|---:|---:|---:|
| 221–400 | 10.1051 | 9.7024 | +402.7 | +4.15% |
| 341–400 | 10.1320 | 9.7293 | +402.7 | +4.14% |
| 221–235 and 341–400 | 10.1322 | 9.7317 | +400.5 | +4.12% |

Delivery over all 180 timed updates

- Original had 2,880/2,880 batches ready at request. Maximum wait was 0.309 ms.
- Fused had 2,880/2,880 batches ready at request. Maximum wait was 0.354 ms.

These windows also differ in input mix. Storage effects can outlast a job, and the comparison cannot isolate their contribution.

## Repeatability of the earlier two-node controls

All three used parent 8433, seed 42, the standard optimizer, background delivery and 1,611,690 valid tokens over 180 timed updates. Placement and run conditions may differ.

| Control | s/update | Valid tokens/s | Active | Counter W/GPU | Clips | Selection ↑ | RMSD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [9552](stack16-delivery-768.json) | 10.0903 | 887.4 | 91.80% | 494.7 | 6 | [0.889818](stack16-delivery-768-quality.json) | 1.007697 |
| [9627](stack16-optimizer-768.json) | 10.0503 | 890.9 | 91.77% | 491.9 | 13 | [0.890019](stack16-optimizer-768-quality.json) | 1.012375 |
| [9888](group-index-batch-768-2x8-pair.json) | 10.0780 | 888.5 | 91.67% | 490.2 | 10 | [0.888487](group-index-batch-768-2x8-quality.json) | 1.015566 |

The widest observed gaps were **40.0 ms/update**, **0.001531 selection** and **0.007870 RMSD**. Three controls give context for run variation. They cannot establish a noise threshold or training equivalence.

## Sensitivity to the two-node control

Only 9955 is matched to [9954](stack16-adds-768-pair.json). Every row reuses [the same fused checkpoint](stack16-adds-768-quality.json) and [timing blocks](stack16-adds-768-pair-blocks.json). Deltas use fused minus control. The last column omits one of five paired evaluation seeds at a time.

| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [9552](stack16-delivery-768.json) | +388.0 | +4.00% | [12/12](stack16-delivery-768-blocks.json) | [−0.001009](stack16-delivery-768-quality.json) | +0.008357 | −0.001341 to −0.000196 |
| [9627](stack16-optimizer-768.json) | +348.0 | +3.59% | [12/12](stack16-optimizer-768-blocks.json) | [−0.001210](stack16-optimizer-768-quality.json) | +0.003679 | −0.001557 to −0.000355 |
| [9888](group-index-batch-768-2x8-pair.json) | +375.7 | +3.87% | [12/12](group-index-batch-768-2x8-pair-blocks.json) | [+0.000321](group-index-batch-768-2x8-quality.json) | +0.000487 | +0.000089 to +0.000506 |
| [9955](stack16-adds-768-pair.json) | +402.7 | +4.15% | [12/12](stack16-adds-768-pair-blocks.json) | [−0.000351](stack16-adds-768-quality.json) | −0.007289 | −0.000417 to −0.000313 |
