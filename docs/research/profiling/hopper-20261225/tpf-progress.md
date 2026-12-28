# Training throughput against historical TurboPairFormer

One node with eight H100s per run. Each comparison covers the same number of updates. Timed throughput includes input waits over updates 221–400. All 200 includes warmup. The allocation also includes setup and validation, excluding queue time. Gains use the ratio of elapsed times for equal work.

| Tokens | Jobs | Seconds/update | Timed gain | All 200 (s) | Gain | Allocation (s) | Gain |
|---:|---|---:|---:|---:|---:|---:|---:|
| 384 | 9052 → 9569 | 5.1198 → 3.8946 | +31.46% | 1031.2 → 802.4 | +28.51% | 1263 → 1034 | +22.15% |
| 384 | 9052 → 10061 | 5.1198 → 3.8827 | +31.86% | 1031.2 → 798.6 | +29.12% | 1263 → 1029 | +22.74% |
| 768 | 9096 → 9626 | 12.3767 → 9.2512 | +33.78% | 2498.3 → 1925.9 | +29.72% | 2728 → 2164 | +26.06% |
| 768 | 9096 → 10013 | 12.3767 → 9.1491 | +35.28% | 2498.3 → 1909.1 | +30.86% | 2728 → 2151 | +26.82% |

| Crop | Trial | Timed tokens | Active | W per GPU | Estimated idle s/update | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 9569 | 494,281 | 75.8 → 81.1% | 341 → 378 | 1.24 → 0.74 | 24.18 → 53.61 |
| 384 | 10061 | 494,281 | 75.8 → 83.1% | 341 → 383 | 1.24 → 0.66 | 24.18 → 53.61 |
| 768 | 9626 | 810,930 | 92.2 → 91.4% | 475 → 511 | 0.97 → 0.79 | 69.12 → 49.08 |
| 768 | 10013 | 810,930 | 92.2 → 92.8% | 475 → 514 | 0.97 → 0.66 | 69.12 → 49.08 |

Idle time estimates use one minus sampled GPU activity. Collective waits can count as activity. Watts are the timed gauge average. These metrics do not measure Tensor Core utilization.

The [historical jobs](tpf-progress.json) used both TurboPairFormer operators at prefetch depth 8. [9569](zip-wide-12-suffix-gc-reverse.json) used cuEq for both triangle operators, depth 12 and retained activations. It increased memory and clipping against its own control. [10061](zip-index-384-retained-waits.md) kept retention and batched the indexing checks. [9626](stack-softmax-768-pair.json) and [10013](index-optimizer-768-interaction.md) kept depth 8 and still used TurboPairFormer in the trunk. Both 768 rows reuse the same baseline. Several components changed. Equal work counts alone cannot establish equal quality or isolate a specific kernel. Use the [matched pairs](scorecard.html) for attribution.

## How fast were the individual operations?

Median forward plus backward time at 768 tokens on one H100. Each round compared the installed TurboPairFormer package with the modified operation. The percentages measure reductions in call time. A training update includes other work.

| Operation | Median ms | Less time | Faster rounds |
|---|---:|---:|---:|
| [Attention, captured input](tpf-joint-768.json) | 10.570 → 9.750 | 7.76% | 24/24 |
| [Multiplication, synthetic input](tpf-trimul-joint-768.json) | 4.825 → 4.375 | 9.34% | 40/40 |

## Does the gain survive a full PairFormer pass?

[Job 9781](tpf-stack-768.json) timed 48 checkpointed blocks with synthetic weights and inputs at 768 tokens on one H100. Both arms used installed attention. The trial redirected the two width-128 multiplication projections. Backward includes recomputation. The table shows median CUDA phase times and synchronized wall time in ms. Watts use total energy over the timed passes. Activity is the median reading at the end of each pass.

| Arm | Forward | Backward | Wall | W | End activity | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Installed | 975.46 | 3133.23 | 4109.56 | 631.1 | 100% | 25.21 |
| Projection trial | 933.51 | 3089.97 | 4023.06 | 624.8 | 100% | 25.21 |

The trial used 2.10% less median wall time and won 15/16 pairs. Median paired savings were 86.23 ms overall, 84.96 ms with the installed arm first and 88.21 ms with the trial first. Leaving out each balanced group of four pairs gives 86.06 to 86.84 ms.

Across all 16 pairs, throughput increased 1.86%. This includes every slow pass.

Two separate checks matched both outputs bitwise, replay order, inputs and random state. The largest relative L2 error over two input and 2,736 parameter gradients was 0 vs 0 for a repeated control. The trial was within the repeated control maxima when checked separately by gradient group. This excludes builds, imports, additional recycle passes, the rest of the training loop and communication.

## How much does each change add to the other?

[Job 9782](tpf-stack-combo-768.json) ran the same synthetic 48-block pass on one H100, varying the width-32 attention kernels and width-128 multiplication projections independently. Each variant occupied each timing position once per four rounds. The installed control used neither set of hooks. Units and timing boundaries match the preceding table.

**Throughput across all 16 rounds increased 3.03%** with both changes. Elapsed time fell from 65.799 to 63.865 seconds. In the 2 rounds where both changes together did not beat the installed arm, forward times were 1363.0, 1380.2 ms against a median of 923.7 ms.

| Arm | Forward | Backward | Wall | W | End activity | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Installed | 976.18 | 3136.47 | 4113.17 | 629.8 | 100% | 25.21 |
| Attention | 966.13 | 3054.72 | 4021.14 | 631.3 | 100% | 25.21 |
| Multiplication | 934.02 | 3092.73 | 4026.54 | 627.4 | 100% | 25.21 |
| Both | 923.68 | 3011.76 | 3935.48 | 625.2 | 100% | 25.21 |

| Comparison | Less time | Saved ms | Wins | By order (ms) | Omit four (ms) |
|---|---:|---:|---:|---:|---:|
| Installed → Attention | 2.24% | 91.68 | 16/16 | 90.06 / 92.27 | 91.39 to 92.07 |
| Installed → Multiplication | 2.11% | 84.53 | 16/16 | 84.76 / 84.12 | 84.35 to 86.07 |
| Installed → Both | 4.32% | 176.45 | 14/16 | 176.09 / 177.91 | 176.32 to 176.82 |
| Attention → Both | 2.13% | 84.52 | 14/16 | 85.20 / 84.35 | 84.26 to 84.76 |
| Multiplication → Both | 2.26% | 90.58 | 14/16 | 90.45 / 90.73 | 90.05 to 91.01 |

Percent reductions use median wall times. Saved ms use the median of paired differences. Order shows the first variant timed first, then the second timed first. The last column drops one balanced group at a time.

The median interaction was -0.67 ms. Positive values mean that the combined saving exceeded the sum of the individual savings within a round. 6/6 checks matched both outputs and all 2,738 gradients bitwise. 3/3 changes stayed within the repeated control maxima for both gradient groups. The two draws per change repeat across arms. Training also includes input waits, additional passes and communication.

## How often was the GPU fully active?

[Diagnostic repeat 9785](tpf-stack-trace-768.json) sampled the assigned H100 throughout each of 16 measured passes per arm. The observer used a nominal 100 ms interval. Activity and gauge averages weight each sample by time. Full means 100% activity. High means full activity at 630 W or more. Counter watts use the board energy delta over all passes. The power limit was 700 W.

| Arm | Samples | Active | Full | High | Counter W | Gauge W | Slow | Slow with GC | Passes with GC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Installed | 622 | 99.7% | 98.4% | 38.5% | 632.2 | 631.3 | 0 | 0 | 0 |
| Attention | 608 | 99.3% | 97.0% | 55.2% | 638.9 | 638.9 | 0 | 0 | 0 |
| Multiplication | 611 | 99.5% | 96.2% | 34.1% | 627.1 | 629.4 | 0 | 0 | 0 |
| Both | 609 | 98.0% | 95.0% | 29.2% | 622.4 | 622.2 | 2 | 2 | 2 |

Slow counts forwards at least 100 ms above the median for that arm. GC counts a generation-two Python collection during the measured forward or backward. Overlap alone cannot establish causation. NVML averages over its own sampling windows and can miss brief gaps. Throughput with both changes was +2.95% relative to the installed control in this diagnostic. Keep the earlier comparison as the primary timing result.

## How sensitive is throughput to timing order?

[Job 9786](tpf-stack-swap-768.json) exchanged the positions of the installed and combined variants in every timed round. The two warmup rounds and the other two variants retained their original positions. The last column identifies the synthetic draw and position in the round for any generation-two collection.

| Job | Arm | Total s | Active | Counter W | Slow | GC ms | Draw / position |
|---|---|---:|---:|---:|---:|---:|---|
| 9785 | installed | 65.802 | 99.73% | 632.2 | 0 | 0 | — |
| 9785 | both | 63.914 | 97.98% | 622.4 | 2 | 1151 | 206 / 1, 212 / 4 |
| 9786 | installed | 66.789 | 98.00% | 622.2 | 2 | 1257 | 206 / 1, 212 / 4 |
| 9786 | both | 62.919 | 99.76% | 633.7 | 0 | 0 | — |

Throughput changed by +2.95% and +6.15% in the two orders. Counting all 32 passes per arm gives 132.591 → 126.834 s and **+4.54% throughput**. Omitting the same draw from both schedules in turn gives +4.48% to +4.56%. These diagnostics share inputs and do not measure training throughput.

| Pooled arm | Active | Full | Full and ≥630 W | Counter W |
|---|---:|---:|---:|---:|
| installed | 98.86% | 96.65% | 35.09% | 627.1 |
| both | 98.87% | 96.60% | 34.29% | 628.0 |

12/12 numerical checks matched both outputs and all gradients bitwise. Each run repeats the same two draws for each of three changes. The pooled activity values weight passes by duration.

## Can both changes run on the same training inputs?

Yes. [Job 9799](tpf-dual-live-768.json) replayed five updates on eight H100s. Both operations passed their comparisons across all 40 draws. Each covered 14,976 forwards. The attention change also passed 4,160 backward comparisons. Multiplication retained the installed backward. All 34,112 random-state checks and 6,240 gradient checks passed. The installed implementation supplied the training outputs throughout this replay. The separate timing tests below measure throughput.

## What changed when we replaced only selected TurboPairFormer calls?

Each comparison at 768 tokens used eight H100s with a fresh control, depth 8, background delivery and the standard optimizer. Blocks cover 15 timed updates each. Clipped draws include all 1,600 rank updates per arm. Compare each trial with its own control.

| Change | Jobs | Seconds/update | Timed gain | Faster blocks | Allocation gain | Clipped draws |
|---|---:|---:|---:|---:|---:|---:|
| [Width-32 attention · seed 42](stack-joint-768-pair.json) | 9573 → 9574 | 9.8734 → 9.7679 | +1.08% | [11/12](stack-joint-768-pair-blocks.json) | +0.46% | 1 → 3 |
| [Width-128 multiplication projections · seed 42](tpf-tri-768-pair.json) | 9714 → 9715 | 9.9343 → 9.7727 | +1.65% | [12/12](tpf-tri-768-pair-blocks.json) | +1.25% | 3 → 6 |
| [Width-128 multiplication projections · seed 43](tpf-tri-seed43-768-pair.json) | 9729 → 9730 | 10.0440 → 9.9255 | +1.19% | [12/12](tpf-tri-seed43-768-pair-blocks.json) | +0.83% | 5 → 3 |
| [Both changes · seed 42 · trial first](tpf-dual-768-pair.json) | 9812 → 9811 | 9.9285 → 9.7090 | +2.26% | [12/12](tpf-dual-768-pair-blocks.json) | -17.06% | 4 → 3 |
| [Both changes · seed 43 · control first](tpf-dual-seed43-768-pair.json) | 9836 → 9837 | 10.0881 → 9.8080 | +2.86% | [12/12](tpf-dual-seed43-768-pair-blocks.json) | -16.55% | 2 → 3 |
| [Both changes · concurrent build · seed 42](tpf-overlap-768-pair.json) | 10058 → 10057 | 9.9359 → 9.6669 | +2.78% | [12/12](tpf-overlap-768-pair-blocks.json) | +1.77% | 6 → 2 |
| [Both changes · concurrent build · seed 43](tpf-overlap-seed43-768-pair.json) | 10085 → 10086 | 10.0769 → 9.7971 | +2.86% | [12/12](tpf-overlap-seed43-768-pair-blocks.json) | +2.31% | 1 → 5 |

| Change | Active | W per GPU | 100% active and ≥630 W | Active ms saved | Idle ms saved |
|---|---:|---:|---:|---:|---:|
| Width-32 attention · seed 42 | 92.01% → 91.53% | 509 → 505 | 11.2% → 10.4% | +143.9 | -38.4 |
| Width-128 multiplication projections · seed 42 | 90.76% → 91.17% | 497 → 498 | 8.1% → 6.5% | +106.5 | +55.0 |
| Width-128 multiplication projections · seed 43 | 91.78% → 91.53% | 506 → 499 | 8.4% → 7.3% | +133.5 | -15.0 |
| Both changes · seed 42 · trial first | 91.51% → 91.07% | 501 → 492 | 7.0% → 6.4% | +244.0 | -24.5 |
| Both changes · seed 43 · control first | 91.32% → 91.24% | 499 → 496 | 8.2% → 6.4% | +263.0 | +17.0 |
| Both changes · concurrent build · seed 42 | 91.40% → 91.61% | 498 → 494 | 4.7% → 3.3% | +225.7 | +43.3 |
| Both changes · concurrent build · seed 43 | 91.72% → 91.30% | 503 → 498 | 5.3% → 3.8% | +297.7 | -17.8 |

The joint threshold counts simultaneous readings as a fraction of all samples. The last two columns estimate time saved per GPU per update from the activity readings. A negative value means time increased. Tested separately on seed 42, both changes reduced estimated active time. Only multiplication also reduced estimated idle time.

For the individual changes, both arms paid for a private build. On seed 42, charging compilation to the trial alone would erase the short-run gains on both [attention](stack-build-clock.md) and [multiplication](tpf-tri-768-clock.md) under the measured startup estimates. These trials used a different configuration from the fastest run. Timing alone cannot establish equivalent quality.

On [seed 43](tpf-tri-seed43-768-clock.md), the multiplication trial also paid for compilation alongside its control. See the separate [clipping comparison](tpf-tri-seed43-768-clip.md) for the two schedules. Each seed used a different parent checkpoint and draw order. Both controls ran first.

In the first combined test the installed control ran second, with no extra build or custom hooks. Only the trial paid for both builds. The [startup breakdown](tpf-dual-768-clock.md) separates the measured cold allocation from an estimate with build reuse. The change in order and control overhead limits comparisons with the individual tests. See the [paired results](scorecard.html) for the checkpoint comparison.

The [per-update measurements](tpf-dual-768-power.md) showed lower mean rank time for 155/180 updates. At zero, one, two and three recycles the mean savings were 112, 211, 239, 340 ms respectively. All four groups improved. Only the zero-recycle group saw higher GPU activity.

[Checkpoint comparison](tpf-dual-768-quality.json) on four targets and five paired evaluation seeds. Mean selection moved from 0.888852 to 0.888847. Mean RMSD rose from 1.006081 to 1.019516. Lower RMSD is better. Both differences fall inside the [observed control spread](stack-panel.md). This first comparison alone leaves quality equivalence open.

## Did the combined changes repeat?

Across 360 timed updates per arm, throughput changed by **+2.56%**. The trial won 24/24 blocks. Seed 43 put the installed control first. Both the input schedule and the job order changed, so the two runs cannot isolate an order effect.

The [repeat startup breakdown](tpf-dual-seed43-768-clock.md) includes compilation on the trial alone.

On [seed 43](tpf-dual-seed43-768-power.md), the trial won 157/180 updates by mean rank time. For the 39 two-recycle updates, activity was 91.14% → 91.92% and estimated idle time 932 → 823 ms. The first seed showed 725 → 901 ms in that group.

[Seed 43 checkpoint comparison](tpf-dual-seed43-768-quality.json). Mean selection 0.889450 → 0.887994, mean RMSD 1.002827 → 0.994965. Two training seeds are a limited quality screen.

## Can concurrent compilation pay for itself?

With [concurrent compilation](tpf-overlap-768-clock.md) the trial ran first on seed 42. Steady throughput changed by **+2.78%**. The 200 updates saved 56.10 s. Other costs changed by +16.10 s. The complete allocations took 2299 → 2259 s (**+1.77%** throughput).

[Power and activity](tpf-overlap-768-power.md) cover the 180 timed updates. [Clipping](tpf-overlap-768-clip.md) covers all 200. [Combining these kernels with the faster optimizer runs](tpf-overlap-768-transfer.md) remains a projection.

[Step-400 checkpoint panel](tpf-overlap-768-quality.json) on four targets and five evaluation seeds. Selection changed by +0.000897 and RMSD by -0.007411. One training seed leaves quality uncertain.

## Does the cold start gain repeat?

The installed control ran first on seed 43. Changing the order and the draw schedule together prevents separating their effects. Each trial paid for its own build. Summing time for equal work in each pair gives **+2.82% steady throughput** (452.9 → 465.7 valid tokens/s, 24/24 faster blocks), +2.96% across 400 updates including warmup and **+2.04% including startup** (4643 → 4550 s).

Over 360 timed updates per arm, duration-weighted activity was 91.6 → 91.5% and counter power was 498.7 → 495.1 W/GPU. The table above uses gauge watts. Collective waits count as activity.

[Startup](tpf-overlap-seed43-768-clock.md) · [Power](tpf-overlap-seed43-768-power.md) · [Clipping](tpf-overlap-seed43-768-clip.md)

[Seed 43 checkpoint comparison](tpf-overlap-seed43-768-quality.json) on the same four targets. Selection changed by +0.000449 and RMSD by -0.002398. Selection improved on 3/5 evaluation seeds. Omitting one evaluation seed at a time gives -0.000829 to +0.001975. These short runs cannot establish equivalent quality over a training schedule.

Giving each training seed equal weight, the mean selection change was +0.000673 and the mean RMSD change was -0.004904. Dropping the same evaluation seed from both panels in turn gives selection changes of +0.000178 to +0.000976. All panels use the same four targets.

## How sensitive are the concurrent results to the control?

Each row reuses one of the two concurrent trials and substitutes an earlier [standard optimizer control](stack-repeats-768.md) on the same training seed. The controls differ in startup and instrumentation. Only the two matched comparisons above measure the effect including startup. Min ms is the smallest per-update saving after removing two adjacent blocks.

| Seed | Trial | Other control | Steady gain | Faster blocks | Min ms | Δ selection ↑ | Δ RMSD ↓ | Δ active pp | Δ W/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | [10057](tpf-overlap-768-pair.json) | [9714](tpf-tri-768-pair.json) | +2.77% | 12/12 | +256.5 | +0.001368 | −0.011943 | +0.85 | −5.61 |
| 42 | [10057](tpf-overlap-768-pair.json) | [9725](group-index-batch-768-pair.json) | +2.78% | 12/12 | +253.6 | +0.000616 | −0.007145 | +0.60 | −3.93 |
| 42 | [10057](tpf-overlap-768-pair.json) | [9812](tpf-dual-768-pair.json) | +2.71% | 12/12 | +240.9 | −0.000257 | +0.001021 | +0.10 | −5.23 |
| 42 | [10057](tpf-overlap-768-pair.json) | [9874](group-index-batch-768-reverse-pair.json) | +2.60% | 12/12 | +233.6 | −0.000409 | +0.000507 | +0.67 | −4.34 |
| 42 | [10057](tpf-overlap-768-pair.json) | [9518](stack-adds-768-pair.json) | +2.66% | 12/12 | +244.3 | −0.000947 | −0.019057 | +0.25 | −11.46 |
| 43 | [10086](tpf-overlap-seed43-768-pair.json) | [9729](tpf-tri-seed43-768-pair.json) | +2.52% | 12/12 | +236.4 | +0.001010 | +0.001842 | −0.48 | −6.38 |
| 43 | [10086](tpf-overlap-seed43-768-pair.json) | [9783](group-index-batch-768-seed43-pair.json) | +2.81% | 12/12 | +262.9 | +0.001504 | +0.021791 | +0.04 | −3.16 |
| 43 | [10086](tpf-overlap-seed43-768-pair.json) | [9836](tpf-dual-seed43-768-pair.json) | +2.97% | 12/12 | +276.7 | +0.000807 | +0.006552 | −0.01 | −4.30 |
| 43 | [10086](tpf-overlap-seed43-768-pair.json) | [9939](stack-seed43-plain-adds-768-pair.json) | +2.55% | 12/12 | +240.8 | −0.000253 | +0.005993 | −0.41 | −12.22 |
