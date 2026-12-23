# How input dimensions changed the work

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The largest alignment tensors accounted for 197 of 872 draws and 61 of 109 last arrivals at the first gradient reduction.

![Service time by alignment size](../figures/depth.svg)

| Alignment rows | Draws | Mean MSA ms | Last arrivals | Last per draw |
|---|---:|---:|---:|---:|
| 16,384 | 197 | 5,466.4 | 61 | 31.0% |
| Below 16,384 | 675 | 920.0 | 48 | 7.1% |

We joined the [S06 loader dimensions](../exports/dims.json) to [M01 timing](../exports/panel/M01-timeline.json) by step and rank across 221–329. Both runs used the same audited 384-token replay on eight ranks. S01 reproduced the same exported dimensions and counts on all 192 overlapping draws through 244. M01 lacks its own shape log. We assume the replay preserved these dimensions. Worker service includes prefetched work, so it can exceed exposed wait. Variation in chain count, template content, cache state and preprocessing also matters. Observations within each update compete for last place and share resources.

| Capture | Step | Rank | Valid tokens | Atoms | Chain IDs | MSA rows |
|---|---:|---:|---:|---:|---:|---:|
| S01 | 236 | 0 | 384 | 6,338 | 9 | 16,384 |
| S01 | 237 | 0 | 384 | 3,025 | 2 | 3,291 |
| S01 | 242 | 2 | 384 | 6,847 | 16 | 16,384 |
| S06 | 329 | 7 | 384 | 5,628 | 24 | 16,384 |
| S04 | 244 | 2 | 640 | 6,826 | 16 | 16,384 |
| S05 | 244 | 2 | 768 | 14,388 | 20 | 16,384 |

MSA rows are the pre-collation tensor dimension. Source depth before selection and the number of distinct sequences are unknown. Counts of distinct chain IDs can include padding. All observed template tensors have four slots. The masks needed to distinguish filled slots were absent from this export. At 244 the atom count on rank 2 more than doubled from 640 to 768. The atom-pair grid would grow by 4.44× if dense. This helps explain [L03](../results/L03.md) and [L04](../results/L04.md), although the two crops reach their run maxima at different times.

Run `samples.py` with S01, S04, S05 and S06 attempt directories on a worker. Rebuild with `python3 scripts/openbind/profiling/context_report.py`. [Input study](input.md) · [Memory](memory.md)
