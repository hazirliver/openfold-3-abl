# Copy sequences before matrix multiplication at 768 tokens

Job 9359, rank 0, updates 233–237. Each row tracks a different phase or copy kernel. Counts cover all five updates. Times are summed device milliseconds per update, including queued work.

| Phase | Copy | Pairs before GEMM | With lead | Full | Full per step | Matched copies, ms | Of which full, ms | GEMM, ms | All copies of this shape, ms |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| Backward | BF16 | 80 | 80 | 80 | 16, 16, 16, 16, 16 | 71.40 | 71.40 | 3.01 | 148.24 |
| Backward | FP32 | 40 | 40 | 40 | 8, 8, 8, 8, 8 | 39.48 | 39.48 | 3.26 | 86.43 |
| Auxiliary heads | FP32 | 40 | 40 | 40 | 8, 8, 8, 8, 8 | 39.46 | 39.46 | 3.28 | 53.06 |

Each pair precedes a specific GEMM. The lead is one mixed-type copy for BF16 or a multiply for FP32. Full BF16 context requires two preceding mixed-type copies. There are 40 disjoint pairs of consecutive full BF16 sequences. Full FP32 context requires another copy of the same shape and layer normalization immediately after the GEMM.

The two copies in each sequence with a lead total **150.33 ms/update**. Halving only these durations could save at most 75.17 ms/update before overlap. These copies are already included in the shape totals. GEMM and surrounding operations receive no savings credit.

Adjacency uses device start order within one stream and one issuing host span. Transfers and fills are ignored. Earlier 384-token traces suggested the sequences to check. The matches cannot identify the call site, prove a dependency or establish which copies can be removed.
