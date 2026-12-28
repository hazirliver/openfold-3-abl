# Repeated comparisons at 768 tokens

Each row compares a trial with its own control. All use background delivery. On 1×8, the first two additions rows and softmax runs use a batched optimizer. Other 1×8 runs use the standard optimizer. Both arms of each triangle pair pay for a private build. The indexing trials include ordering and batching. The trial-first indexing repeat uses the same seed-42 draws. See the [comparison across both orders](group-index-batch-768-reverse-power.md). The two-host indexing trials kept the standard optimizer. Seed 42 ran the control first and seed 43 ran indexing first. See [comparisons with earlier controls](group-index-batch-768-2x8-transfer.md). See [ordered additions across both optimizers](stack-seed43-adds-768.md). For attention and multiplication, only the trial pays for both cold builds and installs custom hooks. Training seed and launch order change together, so we cannot separate their effects. Both arms of the softmax comparison use ordered additions. Do not add gains across rows.

| Change | Train seed | Control → trial | Throughput | Full allocation | Faster blocks | Δ GPU active (pp) | Δ counter W/GPU | Panel | Δ selection ↑ | Δ RMSD ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordered additions | 42 | [9588 → 9589](stack-loop-adds-768-pair.json) | +3.88% | +3.30% | [12/12](stack-loop-adds-768-pair-blocks.json) | −0.18 | −0.80 | [9624](stack-loop-adds-768-quality.json) | −0.000450 | −0.001774 |
| Ordered additions | 43 | [9669 → 9670](stack-seed43-adds-768-pair.json) | +3.60% | +3.02% | [12/12](stack-seed43-adds-768-pair-blocks.json) | +1.55 | −1.72 | [9704](stack-seed43-adds-768-quality.json) | +0.001125 | +0.002757 |
| Incremental softmax | 42 | [9625 → 9626](stack-softmax-768-pair.json) | +1.14% | +0.97% | [11/12](stack-softmax-768-pair-blocks.json) | −0.16 | +1.94 | [9664](stack-softmax-768-quality.json) | +0.002363 | −0.004244 |
| Incremental softmax | 43 | [9705 → 9706](stack-seed43-softmax-768-pair.json) | +0.90% | +0.77% | [10/12](stack-seed43-softmax-768-pair-blocks.json) | −0.06 | +0.55 | [9724](stack-seed43-softmax-768-quality.json) | +0.001974 | +0.029129 |
| 2×8 optimizer batching | 42 | [9627 → 9628](stack16-optimizer-768.json) | +2.51% | +2.11% | [12/12](stack16-optimizer-768-blocks.json) | +0.85 | +9.25 | [9666](stack16-optimizer-768-quality.json) | −0.001221 | +0.003886 |
| 2×8 optimizer batching | 43 | [9702 → 9703](stack16-seed43-optimizer-768.json) | +2.62% | +1.90% | [12/12](stack16-seed43-optimizer-768-blocks.json) | +0.40 | +9.47 | [9722](stack16-seed43-optimizer-768-quality.json) | −0.000712 | −0.009526 |
| Triangle projections | 42 | [9714 → 9715](tpf-tri-768-pair.json) | +1.65% | +1.25% | [12/12](tpf-tri-768-pair-blocks.json) | +0.41 | −2.25 | [9728](tpf-tri-768-quality.json) | +0.001582 | −0.023766 |
| Triangle projections | 43 | [9729 → 9730](tpf-tri-seed43-768-pair.json) | +1.19% | +0.83% | [12/12](tpf-tri-seed43-768-pair-blocks.json) | −0.25 | −4.21 | [9756](tpf-tri-seed43-768-quality.json) | +0.000835 | −0.005784 |
| Batched indexing | 42 | [9725 → 9726](group-index-batch-768-pair.json) | +2.34% | +1.77% | [12/12](group-index-batch-768-pair-blocks.json) | +1.82 | +8.41 | [9731](group-index-batch-768-quality.json) | +0.001872 | −0.016395 |
| Batched indexing | 43 | [9783 → 9784](group-index-batch-768-seed43-pair.json) | +2.17% | +1.65% | [12/12](group-index-batch-768-seed43-pair-blocks.json) | +1.10 | +8.53 | [9798](group-index-batch-768-seed43-quality.json) | −0.000009 | +0.014606 |
| Batched indexing (trial first) | 42 | [9874 → 9873](group-index-batch-768-reverse-pair.json) | +1.74% | +1.32% | [12/12](group-index-batch-768-reverse-pair-blocks.json) | +1.47 | +6.93 | [9886](group-index-batch-768-reverse-quality.json) | −0.000199 | −0.002542 |
| 2×8 batched indexing | 42 | [9888 → 9889](group-index-batch-768-2x8-pair.json) | +2.16% | +1.76% | [12/12](group-index-batch-768-2x8-pair-blocks.json) | +0.63 | +8.04 | [9890](group-index-batch-768-2x8-quality.json) | +0.000635 | +0.006265 |
| 2×8 batched indexing | 43 | [9893 → 9892](group-index-batch-768-2x8-seed43-pair.json) | +1.90% | +1.64% | [12/12](group-index-batch-768-2x8-seed43-pair-blocks.json) | +0.50 | +7.14 | [9927](group-index-batch-768-2x8-seed43-quality.json) | +0.000280 | −0.000300 |
| Ordered additions (standard optimizer) | 42 | [9518 → 9519](stack-adds-768-pair.json) | +3.54% | +2.91% | [12/12](stack-adds-768-pair-blocks.json) | −0.07 | −1.75 | [9572](stack-adds-768-quality.json) | −0.001008 | −0.018144 |
| Ordered additions (standard optimizer) | 43 | [9939 → 9940](stack-seed43-plain-adds-768-pair.json) | +3.39% | +3.13% | [12/12](stack-seed43-plain-adds-768-pair-blocks.json) | −0.10 | −2.61 | [9952](stack-seed43-plain-adds-768-quality.json) | −0.000423 | −0.006471 |
| Attention and multiplication (trial first) | 42 | [9812 → 9811](tpf-dual-768-pair.json) | +2.26% | −17.06% | [12/12](tpf-dual-768-pair-blocks.json) | −0.44 | −4.78 | [9835](tpf-dual-768-quality.json) | −0.000006 | +0.013434 |
| Attention and multiplication (control first) | 43 | [9836 → 9837](tpf-dual-seed43-768-pair.json) | +2.86% | −16.55% | [12/12](tpf-dual-seed43-768-pair-blocks.json) | −0.07 | −3.01 | [9860](tpf-dual-seed43-768-quality.json) | −0.001457 | −0.007862 |

Throughput uses valid tokens/s over updates 221–400. Each block covers 15 matched updates. The [full allocation gain](scorecard-allocations.json) divides control elapsed time by trial elapsed time and subtracts one, including setup and warmup. Deltas are trial minus control. Activity includes collectives.

At 2×8, [9552](stack16-delivery-768-quality.json) also used the standard optimizer with delivery on seed 42. Its selection score differed from [9627](stack16-optimizer-768-quality.json) by −0.000201. The batched optimizer in 9628 scored −0.001020 relative to 9552 and −0.001221 relative to 9627. Only 9627 is the matched control. Two controls on one training seed give limited evidence about run-to-run variation.

Seeds 42 and 43 use different draws and parent checkpoints. The 1×8 parents are 8051 and [9662](stack-seed43-parent.json). The 2×8 parents are 8433 and [8529](stack16-seed43-audit.json). Each panel evaluates two step-400 checkpoints on four targets with five evaluation seeds. These repeats cannot establish quality equivalence.

## Sensitivity to a different control on the same training seed

For seed 42 there are 5 trials and controls. For seed 43 there are 4 of each. Compare each trial with every other control on its training seed. All use the standard optimizer and background delivery. Launch paths and instrumentation differ. These checks reuse trials. Use the matched controls above to estimate effects.

| Train seed | Trial | Other control | Timed gain | Faster blocks | Min ms saved | Δ selection ↑ | Δ RMSD ↓ | Δ active pp | Δ counter W/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | [9715](tpf-tri-768-pair.json) | [9725](group-index-batch-768-pair.json) | +1.67% | 12/12 | +153.3 | +0.000831 | −0.018968 | +0.16 | −0.57 |
| 42 | [9715](tpf-tri-768-pair.json) | [9812](tpf-dual-768-pair.json) | +1.59% | 12/12 | +143.3 | −0.000042 | −0.010802 | −0.34 | −1.87 |
| 42 | [9715](tpf-tri-768-pair.json) | [9874](group-index-batch-768-reverse-pair.json) | +1.48% | 12/12 | +127.7 | −0.000194 | −0.011316 | +0.23 | −0.97 |
| 42 | [9715](tpf-tri-768-pair.json) | [9518](stack-adds-768-pair.json) | +1.54% | 12/12 | +142.4 | −0.000732 | −0.030880 | −0.19 | −8.10 |
| 42 | [9726](group-index-batch-768-pair.json) | [9714](tpf-tri-768-pair.json) | +2.32% | 12/12 | +209.4 | +0.002624 | −0.021193 | +2.07 | +6.73 |
| 42 | [9726](group-index-batch-768-pair.json) | [9812](tpf-dual-768-pair.json) | +2.26% | 12/12 | +205.4 | +0.000999 | −0.008229 | +1.32 | +7.12 |
| 42 | [9726](group-index-batch-768-pair.json) | [9874](group-index-batch-768-reverse-pair.json) | +2.15% | 12/12 | +193.0 | +0.000847 | −0.008743 | +1.89 | +8.01 |
| 42 | [9726](group-index-batch-768-pair.json) | [9518](stack-adds-768-pair.json) | +2.21% | 12/12 | +203.1 | +0.000309 | −0.028307 | +1.47 | +0.88 |
| 42 | [9811](tpf-dual-768-pair.json) | [9714](tpf-tri-768-pair.json) | +2.32% | 12/12 | +200.5 | +0.001619 | +0.000470 | +0.31 | −5.16 |
| 42 | [9811](tpf-dual-768-pair.json) | [9725](group-index-batch-768-pair.json) | +2.34% | 12/12 | +204.9 | +0.000867 | +0.005268 | +0.05 | −3.48 |
| 42 | [9811](tpf-dual-768-pair.json) | [9874](group-index-batch-768-reverse-pair.json) | +2.15% | 11/12 | +177.7 | −0.000158 | +0.012921 | +0.12 | −3.89 |
| 42 | [9811](tpf-dual-768-pair.json) | [9518](stack-adds-768-pair.json) | +2.21% | 11/12 | +194.0 | −0.000696 | −0.006644 | −0.30 | −11.01 |
| 42 | [9873](group-index-batch-768-reverse-pair.json) | [9714](tpf-tri-768-pair.json) | +1.91% | 12/12 | +164.9 | +0.001578 | −0.014992 | +1.65 | +5.66 |
| 42 | [9873](group-index-batch-768-reverse-pair.json) | [9725](group-index-batch-768-pair.json) | +1.92% | 12/12 | +172.7 | +0.000826 | −0.010194 | +1.40 | +7.34 |
| 42 | [9873](group-index-batch-768-reverse-pair.json) | [9812](tpf-dual-768-pair.json) | +1.85% | 12/12 | +166.4 | −0.000047 | −0.002028 | +0.90 | +6.04 |
| 42 | [9873](group-index-batch-768-reverse-pair.json) | [9518](stack-adds-768-pair.json) | +1.80% | 12/12 | +162.8 | −0.000737 | −0.022106 | +1.05 | −0.19 |
| 42 | [9519](stack-adds-768-pair.json) | [9714](tpf-tri-768-pair.json) | +3.66% | 12/12 | +341.2 | +0.001306 | −0.011031 | +0.53 | +4.10 |
| 42 | [9519](stack-adds-768-pair.json) | [9725](group-index-batch-768-pair.json) | +3.67% | 12/12 | +342.1 | +0.000555 | −0.006232 | +0.28 | +5.78 |
| 42 | [9519](stack-adds-768-pair.json) | [9812](tpf-dual-768-pair.json) | +3.59% | 12/12 | +325.9 | −0.000318 | +0.001934 | −0.22 | +4.48 |
| 42 | [9519](stack-adds-768-pair.json) | [9874](group-index-batch-768-reverse-pair.json) | +3.48% | 12/12 | +318.3 | −0.000470 | +0.001420 | +0.35 | +5.37 |
| 43 | [9730](tpf-tri-seed43-768-pair.json) | [9783](group-index-batch-768-seed43-pair.json) | +1.48% | 11/12 | +120.9 | +0.001329 | +0.014165 | +0.27 | −0.99 |
| 43 | [9730](tpf-tri-seed43-768-pair.json) | [9836](tpf-dual-seed43-768-pair.json) | +1.64% | 12/12 | +142.2 | +0.000632 | −0.001074 | +0.21 | −2.13 |
| 43 | [9730](tpf-tri-seed43-768-pair.json) | [9939](stack-seed43-plain-adds-768-pair.json) | +1.22% | 12/12 | +112.7 | −0.000427 | −0.001632 | −0.18 | −10.05 |
| 43 | [9784](group-index-batch-768-seed43-pair.json) | [9729](tpf-tri-seed43-768-pair.json) | +1.88% | 12/12 | +166.3 | −0.000503 | −0.005344 | +0.58 | +5.31 |
| 43 | [9784](group-index-batch-768-seed43-pair.json) | [9836](tpf-dual-seed43-768-pair.json) | +2.32% | 12/12 | +211.7 | −0.000706 | −0.000633 | +1.04 | +7.39 |
| 43 | [9784](group-index-batch-768-seed43-pair.json) | [9939](stack-seed43-plain-adds-768-pair.json) | +1.91% | 12/12 | +168.3 | −0.001766 | −0.001192 | +0.65 | −0.53 |
| 43 | [9837](tpf-dual-seed43-768-pair.json) | [9729](tpf-tri-seed43-768-pair.json) | +2.41% | 12/12 | +221.4 | −0.001254 | −0.012572 | −0.54 | −5.09 |
| 43 | [9837](tpf-dual-seed43-768-pair.json) | [9783](group-index-batch-768-seed43-pair.json) | +2.70% | 12/12 | +250.8 | −0.000760 | +0.007377 | −0.01 | −1.87 |
| 43 | [9837](tpf-dual-seed43-768-pair.json) | [9939](stack-seed43-plain-adds-768-pair.json) | +2.44% | 12/12 | +225.8 | −0.002516 | −0.008421 | −0.47 | −10.93 |
| 43 | [9940](stack-seed43-plain-adds-768-pair.json) | [9729](tpf-tri-seed43-768-pair.json) | +3.36% | 12/12 | +308.6 | +0.000840 | −0.010623 | −0.17 | +3.23 |
| 43 | [9940](stack-seed43-plain-adds-768-pair.json) | [9783](group-index-batch-768-seed43-pair.json) | +3.66% | 12/12 | +340.3 | +0.001334 | +0.009327 | +0.35 | +6.45 |
| 43 | [9940](stack-seed43-plain-adds-768-pair.json) | [9836](tpf-dual-seed43-768-pair.json) | +3.82% | 12/12 | +358.5 | +0.000637 | −0.005912 | +0.29 | +5.32 |

Minimum savings show the smallest gain left after omitting any two adjacent 15-update blocks. Each comparison uses the slowest remaining rank for each arm. Differences in compilation costs make allocation times unsuitable for these comparisons.

## Softmax RMSD by training seed

Each comparison covers four targets and five evaluation seeds. Positive RMSD changes are worse. The last two columns give the range of means after leaving out each whole group in turn. All 20 changes remain in the primary mean.

| Train seed | Mean | Median | Higher | Exclude largest increase | Omit one seed | Omit one target |
|---:|---:|---:|---:|---:|---:|---:|
| [42](stack-softmax-768-rmsd.json) | −0.004244 | +0.002302 | 12/20 | −0.007839 | −0.009738 to +0.000360 | −0.007563 to +0.002899 |
| [43](stack-seed43-softmax-768-rmsd.json) | +0.029129 | −0.000012 | 10/20 | +0.017062 | +0.020172 to +0.036762 | −0.006199 to +0.041513 |

On training seed 43, one target's mean increased by 0.135114. The other three improved by 0.006199 on average. The increase in the full mean survives removing any one evaluation seed. On seed 42 even the sign of the change depends on which evaluation seed is omitted.
