# Measured tile coverage at 768 tokens

[9667](stack-tiles-768-coverage.json) matched all 352 rank inputs to the 44-update prefix of 9310. All 32 calls per rank and update shared the same reference. Only one count transfer per rank and update was needed. Timings from the instrumented run are excluded.

The table covers 192 timed rank updates. Count a square once if either sample uses at least one directed entry in it. Clip the boundary to the input size. The total weights by actual dense area. The other columns weight each rank update equally.

| Tile side | Total covered | Smallest | Median | Largest |
|---:|---:|---:|---:|---:|
| 16 | 21.64% | 4.93% | 24.48% | 96.67% |
| 32 | 27.44% | 6.04% | 31.74% | 98.89% |
| 64 | 36.42% | 7.71% | 43.47% | 100.00% |
| 128 | 50.53% | 10.82% | 59.75% | 100.00% |

## Projected time saved before gradient synchronization

Active entries across either sample cover 11.00% of the dense area over 192 rank updates (221–244). Area charges a full square for each occupied tile, including boundary padding, relative to the original unpadded squares.

| Job | Tile side | Area | Ideal ms/update | Last rank changed | Half ms/update | Zero ms/update |
|---|---:|---:|---:|---:|---:|---:|
| 9333 | 16 | 21.7% | 103.47 | 1/24 | 51.84 | 0.00 |
| 9333 | 32 | 27.6% | 97.00 | 1/24 | 48.61 | 0.00 |
| 9333 | 64 | 36.9% | 86.55 | 1/24 | 43.38 | 0.00 |
| 9333 | 128 | 51.7% | 69.15 | 1/24 | 34.68 | 0.00 |
| 9349 | 16 | 21.7% | 111.09 | 2/24 | 55.92 | 0.00 |
| 9349 | 32 | 27.6% | 104.70 | 2/24 | 52.73 | 0.00 |
| 9349 | 64 | 36.9% | 94.32 | 2/24 | 47.55 | 0.00 |
| 9349 | 128 | 51.7% | 76.60 | 2/24 | 38.72 | 0.00 |

The [four kernels](stack-compile-768-shape-budget.json) cost a median 2.014 ms per million entries on one GPU over five updates. Assume proportional cost and unchanged overlap. Apply 100%, 50% or 0% of each rank’s positive saving, keep any padding penalty and find the last arrival again for each update on [9333](stack-power-768-sync-9333.json) (synchronous) and [9349](stack-power-768-sync-9349.json) (background delivery). Rank changes refer to the ideal case.

These projections extrapolate beyond some observed sizes. Tile discovery, indexing and lower device throughput could consume all projected gains or cause a slowdown. Verify with matched training.
