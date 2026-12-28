# Sharing attention buffers on eight H100s at 768 tokens

**Run the clean timing pair.** Require ≥100 ms saved in Pairformer plus backward against both ordinary replay controls, faster backward, and lower time excluding input waits and gradient sync.

Measured ms per rank-update across 24 updates. The last column reselects the final rank after applying each phase difference to the original 9349 delivery schedule. Positive values are savings.

| Job | Pairformer | Backward | Combined | Excl. wait, sync | Active | W/GPU | Mean saved | Median saved | Steps faster | Projected last arrival saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [9333](tpf-slot-arrival-9333.json) sync input | 1770.09 | 4905.56 | 6675.65 | 9204.19 | 89.5% | 491 | +112.41 | +121.31 | 20/24 | +49.79 |
| [9349](tpf-slot-arrival-9349.json) delivery | 1774.02 | 4906.18 | 6680.21 | 9205.28 | 91.1% | 504 | +116.96 | +121.72 | 23/24 | +96.00 |
| [9672](tpf-slot-arrival-9672.json) copied | 1784.35 | 4796.68 | 6581.03 | 9053.26 | 89.4% | 484 | +17.79 | +12.24 | 23/24 | +17.14 |
| [9677](tpf-slot-arrival-9677.json) shared | 1779.02 | 4784.22 | 6563.24 | 9043.67 | 89.4% | 485 | — | — | — | — |

[Across 44 updates](tpf-slot-60-share.json), 63,360 buffers reused, zero copies, 9.250 GiB minimum sampled free, no allocator retries or out-of-memory events.

The copied window isolates the incremental change most closely. The original controls used another worker. Delivery changes input. Projected arrivals depend on phase overlap and rank skew. A throughput claim requires a fresh pair with delivery and the same optimizer on both sides.
