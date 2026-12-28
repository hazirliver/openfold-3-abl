# First gradient reduction and size-dependent work

## Measured synthetic H100 timings

N is the atom-mask length. Each probe ran forward and backward for 32 samples in chunks of two. The warm times are medians over six orders after two warmups. Savings use the median of paired differences. The compiled arm includes eager reuse, so its saving against stock already includes the reuse benefit.

| N | Stock ms | Compiled ms | Saved vs stock ms | Saved vs reuse ms | First compiled s | Cold excess s | Payback updates |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,401 | 247.15 | 54.65 | 192.44 | 126.00 | 58.45 | 58.40 | 304 |
| 14,388 | 2439.34 | 483.30 | 1956.10 | 1375.69 | 59.08 | 58.60 | 30 |

Cold excess is the first compiled call minus its warm median. This includes setup and first-use overhead. Payback divides that one-time cost by the paired saving at constant N and rounds up. Both probes used one dynamic graph and met the 1e−5 numerical checks. The compiled results differ slightly from stock.

| N | Stock extra peak MiB | Compiled extra peak MiB | Difference MiB |
|---:|---:|---:|---:|
| 4,401 | 2,144.3 | 629.7 | 1,514.6 |
| 14,388 | 22,906.6 | 6,718.0 | 16,188.6 |

These medians measure the increase in allocated memory above each isolated call’s starting allocation. Full training peak also depends on live activations, concurrent work and which phase sets the peak.

## Depth-8 bounded reader at 384 tokens

Updates 221–329 cover 872 rank updates across eight GPUs. Atom-mask length N averaged 2,744.3 overall and 3,786.4 on the last rank entering the first gradient reduction. Pearson r with N² was 0.714 for host loss time and 0.946 for backward time. Both can include earlier work.

S06 shapes and depth-8 bounded-reader markers are joined by update and rank. A1 confirms the per-update valid-token totals for these shapes. S01 agrees on all 192 overlapping shapes. The markers match A1’s timed token total and seed-42 recycle schedule. Per-draw identity is assumed across captures.

The earlier reuse replay measured stock at 247.35 ms at N = 4,401. Its six paired savings and the hypothetical target times use this baseline. Each compiler row uses its own paired stock control. Normalize to N = 4,401, then scale each saving by (N / 4,401)² before the reduction.

| Scenario | Saving at 4,401 (ms) | Original last (ms) | New last (ms) | Last rank changed | Depth 8 (ms) | Depth 12 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Reuse replay | 66.69 | 54.27 | 53.78 | 4/109 | 22.71 | 37.51 |
| Compiler at 4,401 | 192.44 | 156.60 | 145.80 | 15/109 | 63.17 | 93.31 |
| Compiler at 14,388 | 183.02 | 148.94 | 139.07 | 14/109 | 60.14 | 89.16 |
| Assume 120 ms | 127.35 | 103.64 | 98.84 | 10/109 | 42.25 | 64.56 |
| Assume 90 ms | 157.35 | 128.05 | 120.65 | 12/109 | 51.89 | 77.82 |
| Assume 60 ms | 187.35 | 152.47 | 142.17 | 14/109 | 61.53 | 91.07 |

These are projected mean advances per update. Original last holds the observed rank fixed. New last recomputes the maximum across all ranks with independent updates. Depth columns propagate earlier requests and queue refills across updates and subtract the matching zero-saving case. The model fixes worker service, freezes pre-window work and assumes all shapes use the same loss path. The markers predate graph-loop. Actual overlap, memory pressure and throughput require a clean paired test.

- With the N = 4,401 calibration, recovering one cold start would take roughly 925 updates at depth 8 or 626 at depth 12.
- With the N = 14,388 calibration, recovering one cold start would take roughly 975 updates at depth 8 or 658 at depth 12.

## Earlier cuEq profiler runs

S01, S04 and S05 each have 192 shapes across updates 221–244. Per-update valid-token sums and recycle schedules match the run summaries. The original timelines retain only updates 232–238 and 242. The complete re-export reproduces all eight windows exactly. All 192 rank records per crop match their loader counts and cycles.

Nsight targeted rank 0 and may change which rank arrives last. S01’s original postcheck failed after capture while resolving a relative audit path. A later recheck passed all 352 observed crops. Use S01 as timing evidence only.

| Run | Crop | N across 192 draws | N in original eight | Rank 0 last |
|---|---:|---:|---:|---:|
| S01 | 384 | 446–6,847 | 719–6,847 | 12/24 |
| S04 | 640 | 446–11,231 | 719–11,231 | 11/24 |
| S05 | 768 | 446–14,388 | 719–13,039 | 9/24 |

Projected mean advance in ms per update, with waits held fixed. Each row scales a paired saving at its reference N by the squared size ratio. Payback assumes one cold start and repeated exposure at the 24-update mean after recomputing the last rank.

| Run | Reference N | New last, original 8 | Fixed last, 24 | New last, 24 | Changed | Without 244 | 244 alone | Payback updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S01 | 4,401 | 175.99 | 142.65 | 134.58 | 2/24 | 133.20 | 166.44 | 434 |
| S01 | 14,388 | 167.37 | 135.66 | 128.09 | 2/24 | 126.77 | 158.30 | 458 |
| S04 | 4,401 | 505.91 | 455.94 | 425.92 | 4/24 | 424.10 | 467.93 | 138 |
| S04 | 14,388 | 481.15 | 433.63 | 405.86 | 4/24 | 404.15 | 445.27 | 145 |
| S05 | 4,401 | 832.81 | 695.99 | 686.84 | 2/24 | 627.27 | 2056.76 | 86 |
| S05 | 14,388 | 797.94 | 661.93 | 655.41 | 2/24 | 598.86 | 1956.10 | 90 |

The last two timing columns recompute the latest arrival without update 244 and for that update alone. The original eight omit the 768-token maximum N of 14,388 at update 244. At 768 tokens, update 244 alone contributes 12.4%–12.5% of the projected advance over all 24 updates. Both N² calibrations extrapolate below 4,401 and omit fixed costs, overlap and possible recompiles. The old cuEq traces cannot establish gains on current graph-loop or hybrid runs.
