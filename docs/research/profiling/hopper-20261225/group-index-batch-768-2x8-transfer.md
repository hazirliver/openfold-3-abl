# Batched indexing at 768 tokens

All five pairs use the standard optimizer and background delivery at depth eight. The indexed trial ran first in 9874 → 9873 and 9893 → 9892. Both single-node pairs with seed 42 reuse the same draws. The two-node schedule uses a different parent and global batch.

Across the two 16-GPU comparisons, each arm processed 3,234,743 valid tokens in 360 timed updates. Mean time was 10.158 → 9.956 s or 884.6 → 902.5 valid tokens/s (+2.03%). Indexing won 24/24 blocks. Full allocations took 4,793 → 4,713 s (+1.70% throughput). Training seed and launch order changed together on two hosts.

| Nodes × GPUs | Train seed | Control → indexed | Saved ms | Timed gain | [Allocation gain](scorecard-allocations.json) | p95 saved ms | Faster blocks | Min ms | Δ active pp | Δ W/GPU | Δ joint pp |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×8 | [42](group-index-batch-768-quality.json) | [9725 → 9726](group-index-batch-768-pair.json) | +227.1 | +2.34% | +1.77% | +295.9 | [12/12](group-index-batch-768-pair-blocks.json) | +217.3 | +1.82 | +8.41 | −0.51 |
| 1×8 | [42](group-index-batch-768-reverse-quality.json) | [9874 → 9873](group-index-batch-768-reverse-pair.json) | +169.4 | +1.74% | +1.32% | +136.5 | [12/12](group-index-batch-768-reverse-pair-blocks.json) | +142.0 | +1.47 | +6.93 | +0.85 |
| 1×8 | [43](group-index-batch-768-seed43-quality.json) | [9783 → 9784](group-index-batch-768-seed43-pair.json) | +213.6 | +2.17% | +1.65% | +200.5 | [12/12](group-index-batch-768-seed43-pair-blocks.json) | +197.6 | +1.10 | +8.53 | +0.84 |
| 2×8 | [42](group-index-batch-768-2x8-quality.json) | [9888 → 9889](group-index-batch-768-2x8-pair.json) | +213.1 | +2.16% | +1.76% | +473.8 | [12/12](group-index-batch-768-2x8-pair-blocks.json) | +185.0 | +0.63 | +8.04 | +0.01 |
| 2×8 | [43](group-index-batch-768-2x8-seed43-quality.json) | [9893 → 9892](group-index-batch-768-2x8-seed43-pair.json) | +190.5 | +1.90% | +1.64% | −161.4 | [12/12](group-index-batch-768-2x8-seed43-pair-blocks.json) | +176.9 | +0.50 | +7.14 | +0.56 |

Timed gain uses valid tokens/s on updates 221–400. Allocation gain includes all 200 updates, startup and checks. Savings are per update. Min is the smallest saving after dropping two adjacent 15-update blocks. Power comes from energy counters. Joint is the fraction of readings at 100% GPU activity and ≥630 W on the same board. Both activity changes are in percentage points. Positive savings mean faster updates.

## Sensitivity to the two-node control on seed 42

Only 9888 is matched to [9889](group-index-batch-768-2x8-pair.json). The earlier delivery runs use the same training seed and draw schedule. Placement and run conditions may differ. Blocks pair the control's rank totals with those of [9889](group-index-batch-768-2x8-pair-blocks.json). All rows reuse [one indexed checkpoint](group-index-batch-768-2x8-quality.json). The range omits one of five paired evaluation seeds at a time. Scores show indexed minus control.

| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [9552](stack16-delivery-768.json) | +225.4 | +2.29% | [12/12](stack16-delivery-768-blocks.json) | [−0.000695](stack16-delivery-768-quality.json) | +0.014135 | −0.001198 to +0.000024 |
| [9627](stack16-optimizer-768.json) | +185.4 | +1.88% | [12/12](stack16-optimizer-768-blocks.json) | [−0.000896](stack16-optimizer-768-quality.json) | +0.009457 | −0.001414 to −0.000135 |
| [9888](group-index-batch-768-2x8-pair.json) | +213.1 | +2.16% | [12/12](group-index-batch-768-2x8-pair-blocks.json) | [+0.000635](group-index-batch-768-2x8-quality.json) | +0.006265 | +0.000232 to +0.000931 |

## Sensitivity to the two-node control on seed 43

The trial [9892](group-index-batch-768-2x8-seed43-pair.json) is matched to 9893. Job 9702 is an earlier standard-optimizer run from the same parent. Both rows use the same trial [blocks](group-index-batch-768-2x8-seed43-pair-blocks.json) and [checkpoint](group-index-batch-768-2x8-seed43-quality.json).

| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [9702](stack16-seed43-optimizer-768.json) | +186.9 | +1.86% | [12/12](stack16-seed43-optimizer-768-blocks.json) | [+0.000240](stack16-seed43-optimizer-768-quality.json) | +0.000708 | −0.000454 to +0.000665 |
| [9893](group-index-batch-768-2x8-seed43-pair.json) | +190.5 | +1.90% | [12/12](group-index-batch-768-2x8-seed43-pair-blocks.json) | [+0.000280](group-index-batch-768-2x8-seed43-quality.json) | −0.000300 | −0.001003 to +0.001125 |
