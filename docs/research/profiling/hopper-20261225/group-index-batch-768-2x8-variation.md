# How much do repeated two-node controls differ?

Three control jobs and indexed job 9889 shared the standard optimizer, background delivery, parent 8433, training seed 42, 3,200 draws, 200 learning rates and 16 final replay states. Only [9888 → 9889](group-index-batch-768-2x8-pair.json) used the same devices across arms. Earlier controls [9552](stack16-delivery-768.json) and [9627](stack16-optimizer-768.json) ran on other hosts.

| Jobs | First norm change | First loss change | Clip disagreements | Norm | Capped norm | Rank loss | Update loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9552 → 9627 | 201 | 201 | 17 | 0.248051 | 0.175161 | 0.005060 | 0.002429 |
| 9552 → 9888 | 201 | 201 | 14 | 0.236727 | 0.172233 | 0.005297 | 0.002339 |
| 9627 → 9888 | 201 | 201 | 19 | 0.293121 | 0.185217 | 0.005391 | 0.002588 |
| 9552 → 9889 | 201 | 201 | 16 | 0.336169 | 0.178317 | 0.004764 | 0.002189 |
| 9627 → 9889 | 201 | 201 | 21 | 0.393902 | 0.195837 | 0.005004 | 0.002314 |
| 9888 → 9889 | 201 | 201 | 16 | 0.371855 | 0.183877 | 0.004914 | 0.002236 |

First change means a difference in any logged rank scalar, with warmup from update 201. The final four columns are mean absolute gaps. Capping uses 10 on each rank. Update loss averages ranks first.

These comparisons reuse controls. They describe observed variation on one training seed and cannot establish equivalence. [Matched clipping breakdown](group-index-batch-768-2x8-clip.md).
