# Batch index checks at 768 tokens · gradient clipping · indexed trial first

Job 9873 ran before control 9874. Both seed-42 comparisons read control → indexed. The [control-first pair](group-index-batch-768-clip.md) had 6 clipping disagreements and this repeat had 3. The two comparisons alone cannot isolate the effect of run order.

[9874 → 9873](group-index-batch-768-reverse-pair.json) clipped 2 → 3 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,596 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Range between controls | This pair |
|---|---:|---:|
| Clipping disagreements | 1–8 | 3 |
| Mean loss per update | 0.002330–0.003166 | 0.002449 |
| Norm before clipping | 0.140564–0.201976 | 0.147841 |
| Norm excluding largest difference | 0.134181–0.190608 | 0.130016 |
| Norm capped at 10 | 0.137759–0.177420 | 0.128859 |
| Contribution to capped mean from disagreements | 0.005583–0.040764 | 0.016862 |
| Norm when neither arm clipped | 0.129484–0.151019 | 0.112278 |
| Loss when neither arm clipped | 0.004566–0.005471 | 0.004354 |

The [six earlier controls](stack-variation-768-joint.json) use the same ordered schedule, background delivery and standard optimizer. The 15 comparisons reuse those jobs across several placements. Their range is descriptive. Capping each scalar norm at 10 cannot measure gradient direction or establish checkpoint equivalence.

## How much does the control change the speed estimate?

Only 9874 is matched to 9873. Each row below compares that same trial with an earlier control. The last column gives the least time saved after dropping any two adjacent 15-update blocks, selecting the slowest remaining rank anew in each run.

| Control | s/update | Trial throughput gain | Faster blocks | Min ms saved |
|---|---:|---:|---:|---:|
| [9358](stack-compile-768-receiver-pair-blocks.json) | 9.91006 | +1.66% | 12/12 | +152.67 |
| [9459](group-index-768-pair-blocks.json) | 9.88199 | +1.37% | 11/12 | +116.40 |
| [9490](stack-optimizer-768-pair-blocks.json) | 9.91690 | +1.73% | 12/12 | +151.73 |
| [9518](stack-adds-768-pair-blocks.json) | 9.92356 | +1.80% | 12/12 | +162.85 |
| [9543](stack-head-768-pair-blocks.json) | 9.92313 | +1.79% | 12/12 | +158.50 |
| [9573](stack-joint-768-pair-blocks.json) | 9.87339 | +1.28% | 11/12 | +104.30 |

The prior median was 9.91348 s/update, compared with 9.91780 for the matched control and 9.74841 for the trial. Throughput changed by +1.69% against that median and +1.74% against the matched control. These comparisons reuse the same 12 blocks and one trial. They cannot measure repeatability on another schedule or the cost of startup.
