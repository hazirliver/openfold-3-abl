# Can training start while the Hopper extensions compile?

Two historical runs compiled attention and multiplication serially before starting training. The proposal starts the same private build alongside update 201, runs installed kernels through a fixed boundary and changes both together on every rank. No artifacts cross jobs.

## Measured inputs

| Seed | Installed job | Modified job | Build s | Control allocation s | First 20 updates s |
|---|---:|---:|---:|---:|---:|
| 42 | [9812](tpf-dual-768-pair.json) | [9811](tpf-dual-768-power.json) | [517.85](tpf-dual-768-clock.json) | 2299 | 276.36 |
| 43 | [9836](tpf-dual-seed43-768-pair.json) | [9837](tpf-dual-seed43-768-power.json) | [521.06](tpf-dual-seed43-768-clock.json) | 2344 | 287.82 |

## Estimates for a 200-update allocation

Start gives the first modified update. Margin measures the shortest plausible installed prefix minus build time. Savings charge any remaining build time at the boundary. The 1% budget is the additional cost allowed for checks, loading, switching and contention while retaining a 1% gain over the installed job. A negative budget misses the target.

| Seed | Start | Prefix s | Build margin s | Saved s | Full gain | 1% budget s |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 251 | 574.88–574.91 | +57.03 | +32.28 | +1.42% | +9.51 |
| 43 | 251 | 593.28–593.33 | +72.23 | +41.35 | +1.80% | +18.15 |
| 42 | 266 | 720.34–720.36 | +202.49 | +30.26 | +1.33% | +7.50 |
| 43 | 266 | 748.16–748.18 | +227.11 | +35.85 | +1.55% | +12.65 |
| 42 | 281 | 867.68–867.72 | +349.83 | +27.22 | +1.20% | +4.46 |
| 43 | 281 | 890.61–890.66 | +369.56 | +33.39 | +1.45% | +10.18 |
| 42 | 311 | 1167.20–1167.24 | +649.35 | +19.00 | +0.83% | -3.76 |
| 43 | 311 | 1192.69–1192.71 | +671.63 | +26.91 | +1.16% | +3.70 |

## Sensitivity at a fixed boundary after update 265

Each additional cost below is hypothetical. Prefix slowdown applies to the whole installed prefix, even if compilation ends sooner. The last row charges all three costs together.

| Build factor | Prefix slowdown | Handoff s | Seed 42 | Seed 43 |
|---|---:|---:|---:|---:|
| 1.00× | 0% | 0 | +1.33% | +1.55% |
| 1.25× | 0% | 0 | +1.33% | +1.55% |
| 1.50× | 0% | 0 | -1.12% | +0.10% |
| 1.00× | 2% | 0 | +0.69% | +0.90% |
| 1.00× | 0% | 5 | +1.11% | +1.33% |
| 1.25× | 2% | 5 | +0.47% | +0.68% |

## Assumptions

For each job the original timing report takes the slowest cumulative rank. Per-rank warmup times are unavailable. Bound the installed prefix from both ends using the largest warmup plus the range of elapsed timed prefix durations, and the largest full run minus the range of installed suffix durations. Intersect the ranges and allow 1 µs per timed rank update for clock alignment. Use the longer bound in the projection. For the modified suffix reselect the slowest rank.

This assumes unchanged per-rank work, initial build duration and control costs outside the 200 updates unless explicitly varied. Separate traces cannot establish the effect of CPU contention, GPU context changes, new compilation, graph invalidation or numerical continuity at a switch. The two seeds also reverse launch order.
