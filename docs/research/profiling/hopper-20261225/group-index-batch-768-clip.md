# Batch index checks at 768 tokens · gradient clipping

[9725 → 9726](group-index-batch-768-pair.json) clipped 5 → 3 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,593 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Range between controls | This pair |
|---|---:|---:|
| Clipping disagreements | 1–8 | 6 |
| Mean loss per update | 0.002330–0.003166 | 0.002725 |
| Norm before clipping | 0.140564–0.201976 | 0.223705 |
| Norm excluding largest difference | 0.134181–0.190608 | 0.181996 |
| Norm capped at 10 | 0.137759–0.177420 | 0.155272 |
| Contribution to capped mean from disagreements | 0.005583–0.040764 | 0.028724 |
| Norm when neither arm clipped | 0.129484–0.151019 | 0.127104 |
| Loss when neither arm clipped | 0.004566–0.005471 | 0.004706 |

The [six earlier controls](stack-variation-768-joint.json) use the same ordered schedule, background delivery and standard optimizer. The 15 comparisons reuse those jobs across several placements. Their range is descriptive. Capping each scalar norm at 10 cannot measure gradient direction or establish checkpoint equivalence.

## Do the two largest norms come from the same draw?

Yes. The trial maximum was 94.961945. Its paired control must be at least that large minus the largest absolute gap (66.916023). With unrounded values this equals the control maximum of 28.045921. This was the only draw clipped in both runs. It contributes 0.041823 to the mean absolute norm difference before clipping and zero to the difference after capping. This check concerns scalar magnitudes only.

## How much does the control change the speed estimate?

Only 9725 is matched to 9726. Each row below compares that same trial with an earlier control. The last column gives the least time saved after dropping any two adjacent 15-update blocks, selecting the slowest remaining rank anew in each run.

| Control | s/update | Trial throughput gain | Faster blocks | Min ms saved |
|---|---:|---:|---:|---:|
| [9358](stack-compile-768-receiver-pair-blocks.json) | 9.91006 | +2.07% | 12/12 | +190.56 |
| [9459](group-index-768-pair-blocks.json) | 9.88199 | +1.78% | 12/12 | +159.98 |
| [9490](stack-optimizer-768-pair-blocks.json) | 9.91690 | +2.14% | 12/12 | +195.79 |
| [9518](stack-adds-768-pair-blocks.json) | 9.92356 | +2.21% | 12/12 | +203.05 |
| [9543](stack-head-768-pair-blocks.json) | 9.92313 | +2.21% | 12/12 | +197.09 |
| [9573](stack-joint-768-pair-blocks.json) | 9.87339 | +1.70% | 12/12 | +140.76 |

The prior median was 9.91348 s/update, compared with 9.93593 for the matched control and 9.70879 for the trial. Throughput changed by +2.11% against that median and +2.34% against the matched control. These comparisons reuse the same 12 blocks and one trial. They cannot measure repeatability on another schedule or the cost of startup.
