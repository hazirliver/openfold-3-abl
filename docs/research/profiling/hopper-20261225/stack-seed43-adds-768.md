# Ordered FP32 additions on eight H100s at 768 tokens

Every trial changes two additions before softmax. Both arms use the same optimizer, background delivery and depth 8. Compare each trial with its own control over updates 221–400.

| Train seed | Optimizer | Control → trial | s/update | Saved ms | Timed gain | Allocation gain | Faster blocks | Omit 30, ms saved | Clips |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | Standard | [9518 → 9519](stack-adds-768-pair.json) | 9.9236 → 9.5840 | 339.5 | +3.54% | [+2.91%](scorecard-allocations.json) | [12/12](stack-adds-768-pair-blocks.json) | 329.7 to 349.6 | 5 → 7 |
| 42 | Batched | [9588 → 9589](stack-loop-adds-768-pair.json) | 9.7002 → 9.3378 | 362.4 | +3.88% | [+3.30%](scorecard-allocations.json) | [12/12](stack-loop-adds-768-pair-blocks.json) | 351.7 to 379.5 | 5 → 5 |
| 43 | Batched | [9669 → 9670](stack-seed43-adds-768-pair.json) | 9.8138 → 9.4728 | 341.1 | +3.60% | [+3.02%](scorecard-allocations.json) | [12/12](stack-seed43-adds-768-pair-blocks.json) | 319.5 to 358.7 | 4 → 5 |
| 43 | Standard | [9939 → 9940](stack-seed43-plain-adds-768-pair.json) | 10.0470 → 9.7173 | 329.7 | +3.39% | [+3.13%](scorecard-allocations.json) | [12/12](stack-seed43-plain-adds-768-pair-blocks.json) | 314.7 to 352.0 | 6 → 2 |

Timed throughput increased with both optimizers on both training seeds. Throughput over the full job increased in 4/4. The difference in savings (batched minus standard) was +22.8 ms/update on seed 42 (+8.5 to +49.8) and +11.3 ms/update on seed 43 (-13.4 to +31.7). Each range drops the same 30 updates from all four runs for that seed.

Each optimizer comparison covers 1,631,544 valid tokens per arm across the two timed windows. Rates divide total work by summed time. All four comparisons ran the original first.

| Optimizer | Valid tokens/s | Timed gain | Allocation seconds | Full job gain | Faster blocks |
|---|---:|---:|---:|---:|---:|
| Standard | 453.9 → 469.6 | +3.47% | 4,636 → 4,500 | +3.02% | 24/24 |
| Batched | 464.5 → 481.9 | +3.74% | 4,544 → 4,405 | +3.16% | 24/24 |

Allocation gain uses Slurm elapsed time including startup, all 200 updates and checks. Each block covers 15 updates. The range omits two adjacent blocks at a time. One run per arm leaves placement and run order as possible contributors. Clips count preclip norms above 10 over 1,600 draws.

| Jobs | Valid tokens/s | GPU active | Sampled W/GPU | Counter W/GPU | Full and ≥630 W | Estimated idle s/GPU/update |
|---|---:|---:|---:|---:|---:|---:|
| 9518 → 9519 | 454.0 → 470.1 | 91.4% → 91.3% | 505.6 → 506.6 | 505.8 → 504.0 | 11.5% → 12.0% | 0.857 → 0.834 |
| 9588 → 9589 | 464.4 → 482.5 | 92.2% → 92.1% | 517.4 → 514.1 | 514.6 → 513.8 | 11.2% → 12.0% | 0.753 → 0.742 |
| 9669 → 9670 | 464.5 → 481.3 | 91.2% → 92.7% | 515.9 → 519.9 | 516.8 → 515.1 | 11.5% → 12.2% | 0.866 → 0.689 |
| 9939 → 9940 | 453.8 → 469.2 | 91.7% → 91.6% | 509.5 → 509.1 | 508.4 → 505.8 | 11.5% → 11.9% | 0.833 → 0.815 |

Counter watts come from measured energy over timed updates. Full and ≥630 W is the fraction of sensor readings at 100% activity and at least 90% of the 700 W limit. Estimated idle time multiplies update time by the inactive fraction. Collectives can keep a GPU active.

| Jobs | Evaluation | Δ selection ↑ | Omit one evaluator seed | Positive seeds | Δ RMSD ↓ |
|---|---:|---:|---:|---:|---:|
| 9518 → 9519 | [9572](stack-adds-768-quality.json) | -0.001008 | -0.001259 to -0.000453 | 0/5 | -0.018144 |
| 9588 → 9589 | [9624](stack-loop-adds-768-quality.json) | -0.000450 | -0.000989 to +0.000269 | 2/5 | -0.001774 |
| 9669 → 9670 | [9704](stack-seed43-adds-768-quality.json) | +0.001125 | +0.000435 to +0.001384 | 5/5 | +0.002757 |
| 9939 → 9940 | [9952](stack-seed43-plain-adds-768-quality.json) | -0.000423 | -0.000965 to +0.000461 | 3/5 | -0.006471 |

Each pair uses the same four targets at step 400. The five evaluator seeds rescore fixed checkpoints. Omission ranges describe sensitivity within each pair and cannot establish quality equivalence.
