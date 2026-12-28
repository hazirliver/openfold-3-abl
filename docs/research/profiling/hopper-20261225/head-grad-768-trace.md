# Layout copies after wide attention backward at 768 tokens

Job 9359, rank 0, updates 233–237. Each anchor ends with the wide dQ reduction after four leaf and finalization pairs. The projection backward suggests three BF16 layout copies per anchor. The windows cover up to 32 kernel launches in each direction on one stream within one backward span. Stop at a neighboring anchor. Exclude [previously measured BMM pairs](stack-compile-768-chains.md).

| Update | Anchors | Copies before | Copies after | Exact triples | Triple copy ms |
|---|---:|---:|---:|---:|---:|
| 233 | 104 | 52 | 312 | 104 | 65.824 |
| 234 | 104 | 52 | 312 | 104 | 65.857 |
| 235 | 104 | 52 | 312 | 104 | 67.214 |
| 236 | 104 | 52 | 312 | 104 | 67.273 |
| 237 | 104 | 52 | 312 | 104 | 66.912 |

The full shape took 148.24 ms/update. BMM pairs took 71.40 ms. Exact triples account for **66.62 ms/update**. Other copies took 10.22 ms. Only copies after each anchor enter the triple total. The before window is a comparison and can overlap a preceding after window.

Offsets count launches starting at one after the reduction. The [numeric export](head-grad-768-trace.json) gives each GEMM hash and grid and block dimensions. The table shows the most frequent layouts.

| Anchors | Copy offsets | GEMM offsets | Triple µs per anchor |
|---:|---|---|---:|
| 260 | 2, 3, 4 | 5, 7, 10, 12, 15, 17, 20, 22, 31, 32 | 640.57 |
| 260 | 2, 3, 4 | 5, 7, 10, 12, 15, 17, 21, 23, 30, 32 | 640.50 |

These observations use GPU start order, ignoring transfers and fills. Adjacency cannot prove tensor identity, dependencies or removable cost. Times sum device durations without credit for GEMMs or reductions. Compare identical upstream gradients in both physical layouts with the same matrix products before changing stores. Include any added store cost and verify both input and weight gradients.
