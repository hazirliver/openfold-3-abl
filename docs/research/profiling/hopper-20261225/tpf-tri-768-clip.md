# Triangle projections at 768 tokens · gradient clipping

[9714 → 9715](tpf-tri-768-pair.json) clipped 3 → 6 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,592 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Range between controls | This pair |
|---|---:|---:|
| Clipping disagreements | 1–8 | 7 |
| Mean loss per update | 0.002330–0.003166 | 0.002584 |
| Norm before clipping | 0.140564–0.201976 | 0.209156 |
| Norm excluding largest difference | 0.134181–0.190608 | 0.194053 |
| Norm capped at 10 | 0.137759–0.177420 | 0.184104 |
| Contribution to capped mean from disagreements | 0.005583–0.040764 | 0.034803 |
| Norm when neither arm clipped | 0.129484–0.151019 | 0.150051 |
| Loss when neither arm clipped | 0.004566–0.005471 | 0.004820 |

The [six earlier controls](stack-variation-768-joint.json) use the same ordered schedule, background delivery and standard optimizer. The 15 comparisons reuse those jobs across several placements. Their range is descriptive. Capping each scalar norm at 10 cannot measure gradient direction or establish checkpoint equivalence.

## How much does the control change the speed estimate?

Only 9714 is matched to 9715. Each row below compares that same trial with an earlier control. The last column gives the least time saved after dropping any two adjacent 15-update blocks, selecting the slowest remaining rank anew in each run.

| Control | s/update | Trial throughput gain | Faster blocks | Min ms saved |
|---|---:|---:|---:|---:|
| [9358](stack-compile-768-receiver-pair-blocks.json) | 9.91006 | +1.41% | 12/12 | +129.70 |
| [9459](group-index-768-pair-blocks.json) | 9.88199 | +1.12% | 12/12 | +94.70 |
| [9490](stack-optimizer-768-pair-blocks.json) | 9.91690 | +1.48% | 12/12 | +131.90 |
| [9518](stack-adds-768-pair-blocks.json) | 9.92356 | +1.54% | 12/12 | +142.40 |
| [9543](stack-head-768-pair-blocks.json) | 9.92313 | +1.54% | 12/12 | +133.85 |
| [9573](stack-joint-768-pair-blocks.json) | 9.87339 | +1.03% | 12/12 | +83.90 |

The prior median was 9.91348 s/update, compared with 9.93432 for the matched control and 9.77274 for the trial. Throughput changed by +1.44% against that median and +1.65% against the matched control. These comparisons reuse the same 12 blocks and one trial. They cannot measure repeatability on another schedule or the cost of startup.
