# BF16 additions after wide attention backward

Job 9359, rank 0, updates 233–237. Each row covers 32 kernels after every wide attention reduction in one stream and one backward span. Count the [three copies](head-grad-768-trace.md) at offsets 2–4 and BF16 additions at offsets 8, 13 and 18. These follow the first three pairs of matrix products. The same launches account for all 1,560 instances of the matching GEMM, add and cast sequence in the [previous scan](stack-compile-768-patterns.md).

| Update | Sites | Triple copies ms | Paired adds ms | Other nearby adds ms |
|---|---:|---:|---:|---:|
| 233 | 104 | 65.824 | 46.377 | 22.922 |
| 234 | 104 | 65.857 | 46.427 | 22.957 |
| 235 | 104 | 67.214 | 46.404 | 22.933 |
| 236 | 104 | 67.273 | 46.402 | 22.925 |
| 237 | 104 | 66.912 | 46.387 | 22.938 |

The copies took 66.62 ms/update and the additions took 46.40 ms/update. The **113.01 ms/update** combined device time excludes 22.93 ms of other matching adds and 3.21 ms of other copies or casts in these windows. No matrix product or earlier BMM copy enters that total.

If an existing gradient must be added before the three projected contributions, fusing only the three products risks changing BF16 rounding. Keeping the first add would leave at most **97.48 ms/update** from the copies and two later adds.

The matrix products just before the three adds took 31.10 ms/update. If they compute the input gradients and a single kernel replaces them, saving 93 ms/update allows **491.5 µs/site** for the replacement and added store costs with three adds removed, or **342.1 µs/site** with two. This assumes fully exposed work and unchanged costs elsewhere.

Launch order alone cannot identify operands or prove a speedup. Check actual gradient strides and accumulation order before attempting fusion. Compare the shared input and all weight gradients byte for byte.
