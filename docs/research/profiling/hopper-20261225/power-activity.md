# How far can removing idle time take the H100s?

Across 86 runs in 43 complete [pairs](scorecard.html), compressing the same energy into the estimated active seconds gives at most **567 W** per GPU. Using the direct power gauge instead gives a maximum of 566 W. At least 52.7% of the gap to 700 W falls inside active time under this model.

Selected trials also include the two-host 384-token record, 9468, outside that panel. Some trials have unresolved quality regressions.

| Crop | H100s | Job | Active | 100% and ≥630 W | Gauge | Counter | At full activity* | Gap during activity* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | 8 | [9569](zip-wide-12-suffix-gc-reverse.json) | 81.1% | 0.0% | 378 W | 382 W | ≤471 W | ≥58.4% |
| 384 | 8 | [10060](zip-index-384-retained.json) | 80.6% | 0.0% | 377 W | 381 W | ≤473 W | ≥57.5% |
| 384 | 8 | [10061](zip-index-384-retained.json) | 83.1% | 0.0% | 383 W | 383 W | ≤461 W | ≥62.7% |
| 384 | 8 | [9606](zip-wide-12-reuse.json) | 79.8% | 0.0% | 398 W | 393 W | ≤493 W | ≥53.9% |
| 384 | 16 | [9468](zip16-wide-12-reverse.json) | 79.3% | 0.0% | 375 W | 378 W | ≤476 W | ≥55.1% |
| 384 | 16 | [9602](zip16-bounded-depth.json) | 82.4% | 0.0% | 373 W | 373 W | ≤453 W | ≥62.3% |
| 768 | 8 | [9626](stack-softmax-768-pair.json) | 91.4% | 11.6% | 511 W | 514 W | ≤562 W | ≥67.7% |
| 768 | 16 | [9628](stack16-optimizer-768.json) | 92.6% | 6.0% | 503 W | 501 W | ≤541 W | ≥74.0% |
| 768 | 8 | [9812](tpf-dual-768-pair.json) | 91.5% | 7.0% | 501 W | 500 W | ≤546 W | ≥70.4% |
| 768 | 8 | [9811](tpf-dual-768-pair.json) | 91.1% | 6.4% | 492 W | 495 W | ≤543 W | ≥69.5% |
| 768 | 8 | [9836](tpf-dual-seed43-768-pair.json) | 91.3% | 8.2% | 499 W | 500 W | ≤548 W | ≥69.5% |
| 768 | 8 | [9837](tpf-dual-seed43-768-pair.json) | 91.2% | 6.4% | 496 W | 497 W | ≤545 W | ≥69.7% |
| 768 | 8 | [10058](tpf-overlap-768-pair.json) | 91.4% | 4.7% | 498 W | 498 W | ≤545 W | ≥70.2% |
| 768 | 8 | [10057](tpf-overlap-768-pair.json) | 91.6% | 3.3% | 494 W | 494 W | ≤540 W | ≥71.5% |
| 768 | 8 | [10085](tpf-overlap-seed43-768-pair.json) | 91.7% | 5.3% | 503 W | 500 W | ≤545 W | ≥71.1% |
| 768 | 8 | [10086](tpf-overlap-seed43-768-pair.json) | 91.3% | 3.8% | 498 W | 496 W | ≤543 W | ≥70.2% |
| 768 | 8 | [9725](group-index-batch-768-pair.json) | 91.0% | 5.6% | 499 W | 498 W | ≤547 W | ≥68.8% |
| 768 | 8 | [9726](group-index-batch-768-pair.json) | 92.8% | 5.1% | 511 W | 507 W | ≤546 W | ≥74.1% |
| 768 | 8 | [9874](group-index-batch-768-reverse-pair.json) | 90.9% | 4.3% | 500 W | 499 W | ≤548 W | ≥68.5% |
| 768 | 8 | [9873](group-index-batch-768-reverse-pair.json) | 92.4% | 5.1% | 509 W | 506 W | ≤547 W | ≥72.7% |
| 768 | 8 | [9783](group-index-batch-768-seed43-pair.json) | 91.3% | 4.8% | 500 W | 499 W | ≤547 W | ≥69.5% |
| 768 | 8 | [9784](group-index-batch-768-seed43-pair.json) | 92.4% | 5.6% | 506 W | 508 W | ≤550 W | ≥72.2% |
| 768 | 16 | [9888](group-index-batch-768-2x8-pair.json) | 91.7% | 4.5% | 491 W | 490 W | ≤535 W | ≥72.2% |
| 768 | 16 | [9889](group-index-batch-768-2x8-pair.json) | 92.3% | 4.5% | 500 W | 498 W | ≤540 W | ≥73.3% |
| 768 | 16 | [9893](group-index-batch-768-2x8-seed43-pair.json) | 91.7% | 5.9% | 491 W | 491 W | ≤536 W | ≥72.2% |
| 768 | 16 | [9892](group-index-batch-768-2x8-seed43-pair.json) | 92.2% | 6.4% | 496 W | 499 W | ≤541 W | ≥73.0% |
| 768 | 8 | [9518](stack-adds-768-pair.json) | 91.4% | 11.5% | 506 W | 506 W | ≤554 W | ≥68.9% |
| 768 | 8 | [9519](stack-adds-768-pair.json) | 91.3% | 12.0% | 507 W | 504 W | ≤552 W | ≥68.9% |
| 768 | 8 | [9939](stack-seed43-plain-adds-768-pair.json) | 91.7% | 11.5% | 509 W | 508 W | ≤554 W | ≥69.7% |
| 768 | 8 | [9940](stack-seed43-plain-adds-768-pair.json) | 91.6% | 11.9% | 509 W | 506 W | ≤552 W | ≥69.8% |
| 768 | 16 | [9955](stack16-adds-768-pair.json) | 91.6% | 4.2% | 489 W | 489 W | ≤534 W | ≥72.0% |
| 768 | 16 | [9954](stack16-adds-768-pair.json) | 91.4% | 5.1% | 489 W | 489 W | ≤535 W | ≥71.5% |
| 768 | 8 | [9980](index-adds-768-pair.json) | 91.7% | 10.8% | 510 W | 513 W | ≤560 W | ≥68.8% |
| 768 | 8 | [9981](index-adds-768-pair.json) | 91.6% | 11.6% | 514 W | 511 W | ≤558 W | ≥68.8% |
| 768 | 8 | [10012](index-optimizer-768-pair.json) | 91.9% | 5.1% | 503 W | 504 W | ≤548 W | ≥71.0% |
| 768 | 8 | [10013](index-optimizer-768-pair.json) | 92.8% | 5.7% | 514 W | 514 W | ≤554 W | ≥73.0% |
| 768 | 8 | [10042](index-optimizer-seed43-768-pair.json) | 91.7% | 5.4% | 506 W | 506 W | ≤551 W | ≥70.1% |
| 768 | 8 | [10041](index-optimizer-seed43-768-pair.json) | 92.1% | 5.0% | 511 W | 517 W | ≤561 W | ≥69.7% |

The joint column counts readings at 100% GPU activity and at least 630 W on
the same board, as a percentage of all timed readings. The [scorecard](scorecard.html)
lists the counts. Sampling can miss short peaks.

\* **Conditional estimates.** Divide board-counter joules by GPU count and
wall time over updates 221–400 for mean power P. With active fraction u, even
assigning all energy to active time gives only P/u. At most 700 × (1 − u) W
of the 700 − P gap can fall in inactive time if idle power is nonnegative.
The final column gives the remaining fraction of the gap. Values are rounded.
Activity is a sampled estimate and includes collective waits. Counter windows
and activity gauges can differ. The idle intervals can overlap work on other
ranks. This calculation neither predicts a speedup nor limits new kernels.

## Where the 768-token runs saved time

In 12 of 31 comparisons, valid tokens per second, tokens per active GPU-second, activity and mean counter power all rose. These pairs include repeated draws and exploratory changes. Check the [checkpoint scores](stack-repeats-768.md) before adoption.

| Control → trial | GPUs | Change | Tokens/s | Tokens per active GPU-second | Active ms saved | Idle ms saved | Δ active pp | Δ W/GPU | Δ full and ≥630 W pp |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [9357 → 9358](stack-compile-768-receiver-pair.json) | 8 | Background delivery | +3.12% | +1.12% | +101 | +208 | +1.77 | +11.30 | +0.23 |
| [9389 → 9390](stack-loop-768-receiver-pair.json) | 8 | Background delivery | +3.12% | +1.30% | +116 | +186 | +1.63 | +11.49 | +0.02 |
| [9490 → 9491](stack-optimizer-768-pair.json) | 8 | Batch optimizer work | +2.32% | +2.36% | +210 | +15 | -0.03 | +8.88 | +0.70 |
| [9518 → 9519](stack-adds-768-pair.json) | 8 | Fused ordered additions | +3.54% | +3.62% | +317 | +23 | -0.07 | -1.75 | +0.49 |
| [9588 → 9589](stack-loop-adds-768-pair.json) | 8 | Fused ordered additions | +3.88% | +4.08% | +351 | +12 | -0.18 | -0.80 | +0.75 |
| [9669 → 9670](stack-seed43-adds-768-pair.json) | 8 | Fused ordered additions | +3.60% | +1.87% | +164 | +177 | +1.55 | -1.72 | +0.68 |
| [9543 → 9544](stack-head-768-pair.json) | 8 | Direct head-major stores | +1.58% | +1.84% | +163 | -9 | -0.23 | +1.86 | +1.90 |
| [9625 → 9626](stack-softmax-768-pair.json) | 8 | Strided softmax | +1.14% | +1.32% | +111 | -6 | -0.16 | +1.94 | +0.12 |
| [9705 → 9706](stack-seed43-softmax-768-pair.json) | 8 | Strided softmax | +0.90% | +0.96% | +83 | +1 | -0.06 | +0.55 | -0.07 |
| [9573 → 9574](stack-joint-768-pair.json) | 8 | Joint attention tiles | +1.08% | +1.61% | +144 | -38 | -0.48 | -1.43 | -0.77 |
| [9939 → 9940](stack-seed43-plain-adds-768-pair.json) | 8 | Fused ordered additions | +3.39% | +3.51% | +313 | +17 | -0.10 | -2.61 | +0.44 |
| [9691 → 9692](tpf-slot-share-768-pair.json) | 8 | Share checkpoint storage | +1.19% | +0.71% | +63 | +53 | +0.44 | -3.93 | -0.93 |
| [9700 → 9701](bias-norm-mixed-768-pair.json) | 8 | Mixed bias normalization | +1.34% | +1.58% | +142 | -11 | -0.22 | -2.80 | -0.54 |
| [9714 → 9715](tpf-tri-768-pair.json) | 8 | Triangle projections | +1.65% | +1.20% | +107 | +55 | +0.41 | -2.25 | -1.63 |
| [9729 → 9730](tpf-tri-seed43-768-pair.json) | 8 | Triangle projections | +1.19% | +1.47% | +134 | -15 | -0.25 | -4.22 | -1.18 |
| [9725 → 9726](group-index-batch-768-pair.json) | 8 | Batch index checks | +2.34% | +0.33% | +30 | +197 | +1.82 | +8.41 | -0.51 |
| [9874 → 9873](group-index-batch-768-reverse-pair.json) | 8 | Batch index checks | +1.74% | +0.12% | +11 | +159 | +1.47 | +6.93 | +0.85 |
| [9980 → 9981](index-adds-768-pair.json) | 8 | Fused ordered additions | +3.48% | +3.58% | +307 | +19 | -0.08 | -2.41 | +0.79 |
| [10012 → 10013](index-optimizer-768-pair.json) | 8 | Batched optimizer | +2.67% | +1.63% | +138 | +106 | +0.94 | +10.09 | +0.58 |
| [10042 → 10041](index-optimizer-seed43-768-pair.json) | 8 | Batched optimizer | +2.93% | +2.52% | +215 | +56 | +0.36 | +10.97 | -0.42 |
| [9783 → 9784](group-index-batch-768-seed43-pair.json) | 8 | Batch index checks | +2.17% | +0.95% | +86 | +127 | +1.10 | +8.53 | +0.84 |
| [9812 → 9811](tpf-dual-768-pair.json) | 8 | Attention and multiplication | +2.26% | +2.76% | +244 | -24 | -0.44 | -4.78 | -0.59 |
| [9836 → 9837](tpf-dual-seed43-768-pair.json) | 8 | Attention and multiplication | +2.86% | +2.94% | +263 | +17 | -0.07 | -3.01 | -1.83 |
| [10058 → 10057](tpf-overlap-768-pair.json) | 8 | Attention and multiplication with concurrent compilation | +2.78% | +2.55% | +226 | +43 | +0.21 | -3.56 | -1.44 |
| [10085 → 10086](tpf-overlap-seed43-768-pair.json) | 8 | Attention and multiplication with concurrent compilation | +2.86% | +3.33% | +298 | -18 | -0.42 | -3.60 | -1.50 |
| [9551 → 9552](stack16-delivery-768.json) | 16 | Background delivery | +2.82% | +1.05% | +98 | +187 | +1.57 | +9.86 | +0.35 |
| [9627 → 9628](stack16-optimizer-768.json) | 16 | Batch optimizer work | +2.51% | +1.57% | +142 | +104 | +0.85 | +9.25 | +0.37 |
| [9702 → 9703](stack16-seed43-optimizer-768.json) | 16 | Batch optimizer work | +2.62% | +2.17% | +200 | +60 | +0.40 | +9.48 | -0.16 |
| [9888 → 9889](group-index-batch-768-2x8-pair.json) | 16 | Batch index checks | +2.16% | +1.47% | +133 | +80 | +0.63 | +8.04 | +0.01 |
| [9893 → 9892](group-index-batch-768-2x8-seed43-pair.json) | 16 | Batch index checks | +1.90% | +1.35% | +125 | +66 | +0.50 | +7.14 | +0.56 |
| [9955 → 9954](stack16-adds-768-pair.json) | 16 | Fused ordered additions | +4.15% | +4.32% | +383 | +20 | -0.15 | +0.38 | +0.94 |

Multiply wall time by mean sampled activity to estimate active seconds per board. Divide valid tokens by the sum of these seconds across GPUs. The two savings columns partition the change in wall time per update. Negative savings mean more time. Activity includes collective waits, so these estimates cannot identify tensor-core occupancy or place the savings on a particular kernel. Counter power uses a common wall interval across ranks. Averages over individual rank times can differ slightly. The last column uses the joint sample fraction. Small changes can reflect sampling or run order.

**What to target.** Continue overlapping input and CPU work. Also reduce
[time waiting for other ranks](stack-power-768-sync.md) and increase useful
work per active second in backward. The [projection replay](projection-gate-768.json)
sustained about 699 W in isolation. Verify each change with valid tokens per
second, matched replay and checkpoint comparisons.
