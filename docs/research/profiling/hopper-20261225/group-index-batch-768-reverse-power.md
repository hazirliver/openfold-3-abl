# Does batched indexing benefit from running second?

Two orders on the same eight H100s, training seed 42, 768 tokens and standard optimizer. Arrows always read control → indexed. Over 360 timed updates per arm, throughput changed by **+2.04%**. Including setup, warmup and verification over 400 updates per arm, it changed by **+1.54%**. Both use pooled seconds for equal work.

| Ran first | Jobs | s/update | Throughput | Faster blocks | Allocation s | Allocation gain | p95 saved ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Control | [9725 → 9726](group-index-batch-768-pair.json) | 9.9359 → 9.7088 | +2.34% | [12/12](group-index-batch-768-pair-blocks.json) | 2303 → 2263 | +1.77% | +295.9 |
| Indexed | [9874 → 9873](group-index-batch-768-reverse-pair.json) | 9.9178 → 9.7484 | +1.74% | [12/12](group-index-batch-768-reverse-pair-blocks.json) | 2303 → 2273 | +1.32% | +136.5 |

| Ran first | Faster draws | GPU active % | Counter W/GPU | Full % | Full and ≥630 W % | Idle saved ms |
|---|---:|---:|---:|---:|---:|---:|
| [Control](group-index-batch-768-power.json) | 155/180 | 91.01 → 92.83 | 498.3 → 506.7 | 74.8 → 78.5 | 5.6 → 5.1 | +197.2 |
| [Indexed](group-index-batch-768-reverse-power.json) | 152/180 | 90.94 → 92.41 | 498.7 → 505.6 | 74.5 → 77.6 | 4.3 → 5.1 | +158.7 |

The next table pairs each update with the same update in the other order. A win means lower mean rank time. The two counts require the same sign in both orders. Savings and hardware deltas average the two orders. Min drops the same adjacent pair of 15-update blocks from both comparisons and reports the smallest remaining saving.

| Recycles | Won twice | Lost twice | Saved ms | Min ms | Idle saved ms | Δ active pp | Δ W/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 133/180 | 6/180 | +198.3 | +184.1 | +177.9 | +1.65 | +7.67 |
| 0 | 37/49 | 1/49 | +179.3 | +168.9 | +244.8 | +2.70 | +7.58 |
| 1 | 36/48 | 2/48 | +240.5 | +212.0 | +120.9 | +1.05 | +8.58 |
| 2 | 32/43 | 1/43 | +185.1 | +153.5 | +211.5 | +1.92 | +6.50 |
| 3 | 28/40 | 2/40 | +185.0 | +148.0 | +128.3 | +1.01 | +7.87 |

Counter watts use total joules over board time. Full counts 100% activity readings. Two-second samples include collective waits. Idle time is estimated from inactive fractions. Throughput uses the slowest cumulative rank. Time and order changed together and both runs reused the same draws.

| Ran first | Panel | Clips | Δ selection ↑ | Higher | Δ RMSD ↓ |
|---|---:|---:|---:|---:|---:|
| Control | [9731](group-index-batch-768-quality.json) | 5 → 3 | +0.001872 | 5/5 | -0.016395 |
| Indexed | [9886](group-index-batch-768-reverse-quality.json) | 2 → 3 | -0.000199 | 3/5 | -0.002542 |

Each panel compares the step-400 checkpoints on the same four targets and five evaluation seeds. Repetition on one training seed cannot establish quality equivalence.

[Both training seeds](group-index-batch-768-power.md) · [Allocation times](scorecard-allocations.json)
