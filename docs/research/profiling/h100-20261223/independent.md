# Independent check of the fresh measurements

## Clean controls

I recalculated all nine contrasts from 15 clean exports linked below. Each run resumed at 200 and contributed 180 timed updates from 221 through 400, eight crops per update. The final cumulative timestamp agrees with the synchronized elapsed time to within 0.51 µs. I checked the 700 W setting, per-run throughput, valid tokens within each crop width, recycle sequence and exported placement references. The portable data record the placement checks without exposing device identifiers.

For groups A, B and C the ratio is native or Triton time divided by cuEq time at 384. It equals cuEq throughput divided by the other backend’s throughput. For D, E and F it is 768 time divided by 640 time, a **time penalty** for 768 when above one. Positive differences mean extra time in the named arm compared with cuEq 384 or cuEq 640, respectively.

| Arm | Three paired ratios in group order | Median change | Mean ms/update | Median ms/update |
|---|---|---:|---:|---:|
| native | 1.12106 / 1.11217 / 1.11631 | +11.63% | +804.8 | +804.3 |
| triton | 1.04093 / 1.02627 / 1.02941 | +2.94% | +222.5 | +203.4 |
| 768 | 1.29294 / 1.28973 / 1.29290 | +29.29% | +2932.7 | +2937.3 |

Only three paired restarts inform each row. The observed extremes describe run variation. With three pairs, resampling the median has both endpoints of the observed range in the central 95% interval. These samples do not support a precise confidence bound.

### Time by recycle count

I converted each cumulative timestamp to integer microseconds, differenced consecutive boundaries and first summed within each arm and recycle count. I then subtracted paired arm totals and averaged over the three pairs. The entries are seconds per 180-update run. Parentheses give update counts. Intermediate boundaries are host observations and can include asynchronous work from adjacent updates.

| Arm | 0 (49) | 1 (48) | 2 (43) | 3 (40) | 0–1 (97) | 2–3 (83) | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | +10.995 | +16.731 | +48.760 | +68.385 | +27.726 | +117.145 | +144.871 |
| triton | -0.441 | +0.645 | +11.116 | +28.738 | +0.205 | +39.854 | +40.059 |
| 768 | +127.362 | +140.452 | +129.874 | +130.192 | +267.815 | +260.067 | +527.881 |

[A1](exports/panel/A1.json) · [A2](exports/panel/A2.json) · [A3](exports/panel/A3.json) · [B1](exports/panel/B1.json) · [B2](exports/panel/B2.json) · [B3](exports/panel/B3.json) · [C1](exports/panel/C1.json) · [C2](exports/panel/C2.json) · [C3](exports/panel/C3.json) · [D1](exports/panel/D1.json) · [D2](exports/panel/D2.json) · [E1](exports/panel/E1.json) · [E2](exports/panel/E2.json) · [F1](exports/panel/F1.json) · [F2](exports/panel/F2.json)

All paired ratios, elapsed differences, recycle totals and summary statistics reconcile with the [comparison export](exports/comparisons.json) to within the precision of the cumulative series.

## Ready batches

[Regular delivery](exports/panel/R01-timeline.json) and [prefill](exports/panel/R02-timeline.json) used the same sequence of valid token counts and recycles as the first 24 timed updates in A1. The preparation column includes the opening barrier. Rank 0 wait and first reduction arrival spread refer to update 236.

| Run | Preparation s | 221–244 s | Sum s | Wait ms | Spread ms |
|---|---:|---:|---:|---:|---:|
| [R01](exports/panel/R01.json) | 0.001 | 163.514 | 163.515 | 7,537.253 | 8,125.88 |
| [R02](exports/panel/R02.json) | 104.999 | 108.101 | 213.101 | 0.007 | 789.96 |

Prefill took **55.41 s less inside the window** (2,309 ms/update) and **49.59 s more including preparation**. This one diagnostic pair changes loader overlap. It cannot establish a production speedup or bitwise input equality.

## GPU busy time and HBM coverage

For each trace I recomputed busy time from elapsed time minus gaps, and checked the result against summed GPU work minus overlapping work. NCCL alone is a fraction of the same wall interval. For the last three columns I used **non-NCCL kernel work**, excluding explicit copies and memsets. I matched the symbol hash and all six launch dimensions to isolated cases with the same backend and crop. Duplicate signatures count once per live group.

| Trace | Rank | Updates | Busy | NCCL alone | Kernel s | Matched s | Matched share |
|---|---:|---|---:|---:|---:|---:|---:|
| [S01](exports/S01.json) | 0 | 233–237 | 41.0% | 1.8% | 14.367 | 5.529 | [38.5%](exports/coverage/S01.json) |
| [S02](exports/S02.json) | 0 | 233–237 | 63.2% | 0.1% | 24.380 | 11.548 | [47.4%](exports/coverage/S02.json) |
| [S03](exports/S03.json) | 0 | 233–237 | 51.3% | 0.1% | 18.865 | 7.280 | [38.6%](exports/coverage/S03.json) |
| [S04](exports/S04.json) | 0 | 233–237 | 77.2% | 8.5% | 36.463 | 17.414 | [47.8%](exports/coverage/S04.json) |
| [S05](exports/S05.json) | 0 | 233–237 | 82.6% | 3.3% | 53.928 | 27.379 | [50.8%](exports/coverage/S05.json) |
| [S06](exports/S06.json) | 0 | 320–323 | 45.3% | 0.1% | 10.732 | 4.362 | [40.6%](exports/coverage/S06.json) |
| [S07](exports/S07.json) | 1 | 233–237 | 55.1% | 16.3% | 13.498 | 5.531 | [41.0%](exports/coverage/S07.json) |

All seven rows reconcile with the [coverage summary](exports/utilization.json). **No live training kernel has direct HBM counter coverage.** A matching launch can still see different strides, values, cache state and overlap. I checked all 269 [counter rows](exports/counters.csv) against the eight isolated exports. The only launch flagged without a live match was N07 attention backward #14.

Each example below selects the longest launch by ordinary isolated time for its indicated call. The HBM reading is the isolated replay’s percentage of sustained peak DRAM throughput. These values cannot establish time saved in training.

| Case | Call | Ordinal | Ordinary µs | HBM |
|---|---|---:|---:|---:|
| [N02](exports/details/N02.json) | attention backward | 19 | 12,723.987 | 3.77% |
| [N02](exports/details/N02.json) | multiply forward | 3 | 357.438 | 75.79% |
| [N07](exports/details/N07.json) | attention backward | 12 | 451.394 | 89.92% |

## Reproduce

Run `python3 scripts/openbind/profiling/check_headlines.py --check` from the checkout. Omit `--check` to regenerate this page. This independent calculation uses only saved exports. It does not reopen raw GPU traces, checkpoints or job logs. See the [separate rank and loader checks](second-reader.md).
