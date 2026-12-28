# Attention and multiplication at 768 tokens · gradient clipping

[9812 → 9811](tpf-dual-768-pair.json) clipped 4 → 3 of 1,600 draws across all 200 updates. The two runs shared 1 clipped and 1,594 unclipped draws.

The first row counts draws. The remaining rows use absolute differences. The trimmed mean excludes each pair’s largest gap. The contribution from disagreements divides their summed capped gaps by all 1,600 draws.

| Matched measurement | Range between controls | This pair |
|---|---:|---:|
| Clipping disagreements | 1–8 | 5 |
| Mean loss per update | 0.002330–0.003166 | 0.002396 |
| Norm before clipping | 0.140564–0.201976 | 0.182790 |
| Norm excluding largest difference | 0.134181–0.190608 | 0.151712 |
| Norm capped at 10 | 0.137759–0.177420 | 0.142879 |
| Contribution to capped mean from disagreements | 0.005583–0.040764 | 0.025481 |
| Norm when neither arm clipped | 0.129484–0.151019 | 0.117840 |
| Loss when neither arm clipped | 0.004566–0.005471 | 0.004467 |

The [six earlier controls](stack-variation-768-joint.json) use the same ordered schedule, background delivery and standard optimizer. The 15 comparisons reuse those jobs across several placements. Their range is descriptive. Capping each scalar norm at 10 cannot measure gradient direction or establish checkpoint equivalence.

The trial (9811) ran first. It built both private extension pairs and installed custom hooks for attention and multiplication. The installed control (9812) skipped both builds and hooks. The timed updates include hook overhead and exclude compilation. Earlier control 9573 used custom attention hooks and a private build. The historical rates below show sensitivity to control choice and cannot isolate the effect of either kernel change.

## How much does the control change the speed estimate?

Only 9812 is matched to 9811. Each row below compares that same trial with an earlier control. The last column gives the least time saved after dropping any two adjacent 15-update blocks, selecting the slowest remaining rank anew in each run.

| Control | s/update | Trial throughput gain | Faster blocks | Min ms saved |
|---|---:|---:|---:|---:|
| [9358](stack-compile-768-receiver-pair-blocks.json) | 9.91006 | +2.07% | 12/12 | +188.40 |
| [9459](group-index-768-pair-blocks.json) | 9.88199 | +1.78% | 11/12 | +152.05 |
| [9490](stack-optimizer-768-pair-blocks.json) | 9.91690 | +2.14% | 12/12 | +183.46 |
| [9518](stack-adds-768-pair-blocks.json) | 9.92356 | +2.21% | 11/12 | +193.95 |
| [9543](stack-head-768-pair-blocks.json) | 9.92313 | +2.21% | 11/12 | +192.50 |
| [9573](stack-joint-768-pair-blocks.json) | 9.87339 | +1.69% | 12/12 | +149.10 |

The prior median was 9.91348 s/update, compared with 9.92851 for the matched control and 9.70903 for the trial. Throughput changed by +2.11% against that median and +2.26% against the matched control. These comparisons reuse the same 12 blocks and one trial. They cannot measure repeatability on another schedule or the cost of startup.
