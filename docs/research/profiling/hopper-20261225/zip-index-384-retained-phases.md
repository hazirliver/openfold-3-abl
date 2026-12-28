# Which worker stages coincide with late inputs at 384?

These 7 positions include every [late input](zip-index-384-retained-waits.md) in either run of the retained comparison. The five earlier traces measured feature preparation at depth 8. The retained runs used depth 12 and a different reader. Historical columns are separate medians across traces. All five agreed on the longest of structure, MSA and template at each position.

| Update | Rank | Feature s | Structure s | MSA s | Longest | Estimated arrival gap s, control → trial |
|---:|---:|---:|---:|---:|---|---:|
| 260 | 2 | 13.91 | 11.79 | 2.19 | Structure | 14.19 → 13.03 |
| 261 | 2 | 4.81 | 1.69 | 3.02 | MSA | 3.82 → 3.65 |
| 264 | 2 | 11.47 | 9.47 | 1.85 | Structure | 11.26 → 10.85 |
| 373 | 3 | 15.59 | 4.96 | 10.42 | MSA | 12.25 → 12.64 |
| 377 | 3 | 12.26 | 3.84 | 8.09 | MSA | 9.71 → 10.06 |
| 385 | 3 | 14.09 | 2.79 | 10.91 | MSA | 10.63 → 10.96 |
| 386 | 3 | 6.13 | 4.44 | 1.52 | Structure | 5.21 → 5.40 |

Median historical feature time was 12.26 s at those positions and 2.65 s at the other 1,433. Of the 7, 5 were in the slowest tenth (≥11.03 s), but 139 other draws in that tenth arrived on time in both runs. At the late positions, historical worker process CPU time was within 1.19% of feature wall time.

At the first delay unique to the trial (update 373, rank 3), the estimated arrival gap grew by only 0.39 s. One draw earlier, the control was already 14.20 s ahead of demand and the trial only 5.27 s ahead. Faster consumption can deplete that lead even if a worker maintains its pace.

## Check the alignment on other draws

The five traces agree on rank order, recycle counts and 494,281 timed valid tokens. We cannot verify cross-run sample identity from these exports. Estimate the gap between consecutive arrivals as the preceding update duration plus the change in ready time relative to request. This assumes requests occur at a fixed offset within each update. Gaps include refill delays and IPC.

Pearson correlation across 1,417 positions ready in both arms on updates 222–399. Compare each gap to historical feature time on the same rank. Shift the historical step either way as a control.

| Run | Previous | Same step | Next |
|---|---:|---:|---:|
| Control | -0.069 | +0.955 | +0.009 |
| Trial | -0.053 | +0.961 | +0.009 |

The alignment supports measuring structure preparation around 260 and 264 on rank 2 and MSA processing around 373, 377 and 385 on rank 3. Keep the full ordered schedule and record worker CPU and wall times, collation and receiver timestamps before attributing the current waits to a specific stage. These observations cannot establish a speedup.
