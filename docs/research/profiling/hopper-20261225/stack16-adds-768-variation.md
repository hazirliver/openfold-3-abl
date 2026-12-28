# Ordered FP32 additions and variation across two-node controls

Four controls and fused job 9954 used 16 H100s, the standard optimizer, background delivery, training seed 42 and parent 8433. All 3,200 draws, 200 learning rates and 16 final replay files matched. The [paired run](stack16-adds-768-pair.json) ran fused job 9954 first, then original job 9955 on the same devices.

| Jobs | First norm change | First loss change | Clip disagreements | Norm | Capped norm | Rank loss | Update loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9552 → 9627 | 201 | 201 | 17 | 0.248051 | 0.175161 | 0.005060 | 0.002429 |
| 9552 → 9888 | 201 | 201 | 14 | 0.236727 | 0.172233 | 0.005297 | 0.002339 |
| 9552 → 9955 | 201 | 201 | 11 | 0.226934 | 0.156399 | 0.004592 | 0.001910 |
| 9627 → 9888 | 201 | 201 | 19 | 0.293121 | 0.185217 | 0.005391 | 0.002588 |
| 9627 → 9955 | 201 | 201 | 16 | 0.294131 | 0.178804 | 0.005260 | 0.002319 |
| 9888 → 9955 | 201 | 201 | 13 | 0.270561 | 0.162605 | 0.004993 | 0.002186 |
| 9552 → 9954 | 201 | 201 | 11 | 0.250341 | 0.162862 | 0.004582 | 0.001958 |
| 9627 → 9954 | 201 | 201 | 20 | 0.318228 | 0.184247 | 0.004982 | 0.002364 |
| 9888 → 9954 | 201 | 201 | 11 | 0.248346 | 0.158733 | 0.004965 | 0.002407 |
| 9955 → 9954 | 201 | 201 | 12 | 0.292909 | 0.161549 | 0.004570 | 0.001989 |

First change means the first update with a different logged scalar on any rank, starting at 201. The final four columns are mean absolute gaps. Capping uses 10 per rank. Update loss averages ranks first.

The matched [clipping comparison](stack16-adds-768-clip.md) had a capped norm gap of 0.161549 versus 0.156399–0.185217 across the six control pairs. The update loss gap was 0.001989 versus 0.001910–0.002588. These comparisons reuse controls on one training seed and cannot establish equivalence.
