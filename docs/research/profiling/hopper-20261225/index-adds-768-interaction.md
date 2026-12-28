# Does fusion still help with batched indexing?

Eight H100s, 768 tokens, seed 42, standard optimizer, compiled loss and depth-eight background delivery throughout. Each timed window includes 810,930 valid tokens. The new pair changes only the additions.

On batched indexing, fusion took **9.6918 → 9.3657 s/update** (+3.48% throughput) and improved 12/12 blocks. The +326.1 ms saving comprises an estimated +19.4 ms of idle time and +306.7 ms of GPU-active time.

Fusion saved 339.5 ms with original indexing. The difference in savings is **−13.4 ms/update**. Omitting the same two adjacent 15-update blocks on all four jobs gives −36.8 to +3.0 ms. Each job reselects the slowest cumulative rank. Negative values indicate smaller savings with batched indexing. Both fusion comparisons ran the original first.

## Did the timing gain persist after the evaluator finished?

The [run log](../../hopper-plan.md#27-december--timing-the-combined-indexing-and-fusion-path) specified updates 341–400 before seeing the timing results. Evaluator 9982 ran on another host and completed before that window on 9980. Job 9981 ran after 9980. Full-window timing remains primary.

| Updates | Original s/update | Fused s/update | Saved ms | Throughput | Extra ms saved vs original indexing |
|---|---:|---:|---:|---:|---:|
| 221–400 | 9.6918 | 9.3657 | +326.1 | +3.48% | −13.4 |
| 341–400 | 9.6612 | 9.3665 | +294.7 | +3.15% | −48.7 |

Delivery across all 180 timed updates

- Original had 1,440/1,440 batches ready. Maximum wait was 0.252 ms.
- Fused had 1,440/1,440 batches ready. Maximum wait was 0.461 ms.

Each arm uses its slowest cumulative rank on the selected blocks. The input mix differs between windows. This check cannot isolate effects of concurrent storage traffic or rule out other jobs.

## Matched comparisons

The two indexing pairs reverse the launch order. Full job includes the [whole allocation](scorecard-allocations.json). Min omits two adjacent blocks. Activity and joint threshold changes are percentage points.

| GPUs | Seed | Control → trial | Saved ms | Timed gain | Full job | p95 saved ms | Faster blocks | Min ms | Δ active | Δ W | Δ joint |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×8 | [42](stack-adds-768-quality.json) | [9518 → 9519](stack-adds-768-pair.json) | +339.5 | +3.54% | +2.91% | +268.2 | [12/12](stack-adds-768-pair-blocks.json) | +329.7 | −0.07 | −1.75 | +0.49 |
| 1×8 | [42](group-index-batch-768-quality.json) | [9725 → 9726](group-index-batch-768-pair.json) | +227.1 | +2.34% | +1.77% | +295.9 | [12/12](group-index-batch-768-pair-blocks.json) | +217.3 | +1.82 | +8.41 | −0.51 |
| 1×8 | [42](group-index-batch-768-reverse-quality.json) | [9874 → 9873](group-index-batch-768-reverse-pair.json) | +169.4 | +1.74% | +1.32% | +136.5 | [12/12](group-index-batch-768-reverse-pair-blocks.json) | +142.0 | +1.47 | +6.93 | +0.85 |
| 1×8 | [42](index-adds-768-quality.json) | [9980 → 9981](index-adds-768-pair.json) | +326.1 | +3.48% | +2.93% | +327.3 | [12/12](index-adds-768-pair-blocks.json) | +312.9 | −0.08 | −2.42 | +0.79 |

## Board counters and checkpoints

| Job | s/update | Valid tokens/s | Active | W/GPU | Joint | Idle ms | Active ms | Clips | Selection ↑ | RMSD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [9518](stack-adds-768-pair.json) | 9.9236 | 454.0 | 91.37% | 505.8 | 11.48% | 857 | 9067 | 5 | [0.889542](stack-adds-768-quality.json) | 1.026159 |
| [9519](stack-adds-768-pair.json) | 9.5840 | 470.1 | 91.30% | 504.0 | 11.97% | 834 | 8750 | 7 | [0.888534](stack-adds-768-quality.json) | 1.008015 |
| [9725](group-index-batch-768-pair.json) | 9.9359 | 453.4 | 91.01% | 498.3 | 5.63% | 893 | 9043 | 5 | [0.887979](group-index-batch-768-quality.json) | 1.014247 |
| [9726](group-index-batch-768-pair.json) | 9.7088 | 464.0 | 92.83% | 506.7 | 5.11% | 696 | 9013 | 3 | [0.889851](group-index-batch-768-quality.json) | 0.997852 |
| [9874](group-index-batch-768-reverse-pair.json) | 9.9178 | 454.3 | 90.94% | 498.7 | 4.29% | 898 | 9020 | 2 | [0.889004](group-index-batch-768-reverse-quality.json) | 1.006595 |
| [9873](group-index-batch-768-reverse-pair.json) | 9.7484 | 462.1 | 92.41% | 505.6 | 5.14% | 740 | 9009 | 3 | [0.888806](group-index-batch-768-reverse-quality.json) | 1.004053 |
| [9980](index-adds-768-pair.json) | 9.6918 | 464.8 | 91.66% | 513.2 | 10.82% | 808 | 8883 | 5 | [0.889591](index-adds-768-quality.json) | 1.014087 |
| [9981](index-adds-768-pair.json) | 9.3657 | 481.0 | 91.58% | 510.7 | 11.61% | 789 | 8577 | 3 | [0.889074](index-adds-768-quality.json) | 1.007031 |

Joint counts readings at 100% activity and ≥630 W on the same GPU. Activity includes collective waits. Estimated idle time multiplies wall time by the inactive fraction. Clips count preclip norms above 10 across 1,600 draws. Scores cover only four targets over five evaluation seeds.

## Historical sensitivity

Relative to the three earlier controls (9518, 9725, 9874), the combined trial changed throughput by +5.90 to +6.09%. The time differences for the new indexed control versus 9726 and 9873 were −17.0 and −56.7 ms/update respectively. Job placement and order can differ across pairs. These historical differences cannot establish a matched gain for the whole combination.

## Sensitivity to the indexed control

Each row compares the same fused job 9981 with one indexed job. Only 9980 is matched. The table reuses the four targets and five evaluation seeds. The last column drops each evaluation seed in turn. Selection and RMSD differences use fused minus control.

| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | Δ RMSD ↓ | Omit one seed, Δ selection |
|---|---:|---:|---:|---:|---:|---:|
| [9726](group-index-batch-768-pair.json) | +343.1 | +3.66% | [12/12](group-index-batch-768-pair-blocks.json) | [−0.000777](group-index-batch-768-quality.json) | +0.009178 | −0.000998 to −0.000327 |
| [9873](group-index-batch-768-reverse-pair.json) | +382.8 | +4.09% | [12/12](group-index-batch-768-reverse-pair-blocks.json) | [+0.000269](group-index-batch-768-reverse-quality.json) | +0.002978 | −0.000064 to +0.000594 |
| [9980](index-adds-768-pair.json) | +326.1 | +3.48% | [12/12](index-adds-768-pair-blocks.json) | [−0.000516](index-adds-768-quality.json) | −0.007057 | −0.001128 to +0.000129 |
