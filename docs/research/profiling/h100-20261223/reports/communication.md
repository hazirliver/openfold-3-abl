# Communication · Separate late arrival from collective execution

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The first rank spent **2,658.2 ms** on average inside the first reduction, almost exactly the **2,657.1 ms** spread in host arrivals.

## Where did ranks wait?

[M01](../results/M01.md) followed eight ranks of stock cuEq at 384 tokens on one H100 node for updates 221–400. All 1,440 rank updates had three host reduction calls within gradient averaging. The training loop in `openfold3/projects/of3_all_atom/runner.py` wraps forward, loss, manual backward and clipping in `no_sync()`. The gradient manager then reduces the global count, per-parameter participation counts and flattened gradients. The marked reductions follow backward. The ranges cannot rule out other asynchronous traffic.

![Spread at entry to first reduction](../figures/arrival.svg)

First and last refer to entry into the **first** reduction in each update. The table compares the duration of that call on those ranks. Measurements are host ms.

| Step | First rank | Last rank | Arrival spread | First call | Last call |
|---|---:|---:|---:|---:|---:|
| 236 | 6 | 0 | 8,126.1 | 8,127.3 | 0.40 |
| 237 | 4 | 0 | 945.9 | 947.0 | 0.39 |
| 242 | 5 | 2 | 10,257.4 | 10,258.8 | 1.12 |
| 320 | 0 | 6 | 686.5 | 687.2 | 0.98 |
| 321 | 1 | 3 | 595.9 | 597.0 | 1.10 |
| 322 | 5 | 7 | 498.2 | 498.8 | 0.51 |
| 323 | 3 | 7 | 475.3 | 476.1 | 1.01 |
| 329 | 2 | 7 | 10,022.3 | 10,023.2 | 1.06 |

At 236 rank 0’s input arrived late, while rank 6 waited over eight seconds in the first reduction. The comparable delay shrank at 237 and changed ranks at 242 and 329. Faster input should move both the latest arrival and early ranks’ return times. A faster link alone cannot make a missing participant arrive earlier.

## Participation and scalar reads

Mean host ms per call across 180 updates, retaining the same two rank selections for all three calls.

| Reduction | Earliest entrant | Latest entrant |
|---|---:|---:|
| Global count | 2,658.189 | 0.941 |
| Participation counts | 1.133 | 2.495 |
| Flat gradients | 5.017 | 5.803 |

The latest entrant averaged 152.3 ms in synchronization and averaging, including 135.2 ms after the final reduction returned. This tail includes unflattening, averaging, copies and any outstanding work. It bounds the local host interval available to remove there. The host calls do not isolate NCCL execution, transferred bytes or network bandwidth.

[S01](../results/S01.md), a separate rank 0 Nsight pass at 233–237, found 4,148 small device-to-host transfers per update in averaging. The CUDA synchronization API intervals there occupied 31.3–32.0 ms per update. These intervals overlap device activity, and neither number isolates the cost of evaluating `if count > 0`. The counts are consistent with one global scalar and a test for each of 4,147 parameter entries. Participation can vary by sample, so using one denominator for all parameters can change the update.

Check `openfold3/core/utils/grad_manager.py:183–240` with a matched replay of the same reduced gradients and active counts. Retain zero-count behavior and validate every gradient before timing. If removing scalar reads leaves the post-reduction tail and full update unchanged, deprioritize this change. Capture operation IDs, actual byte counts and stream dependencies before assigning any residual to interconnect performance.

The marker window took 2.6% less time than a separate uninstrumented control. The short Nsight window took 9.3% longer than its control. Placement and run variation confound both differences. Do not add waiting across ranks or combine overlapping API, GPU and host spans.

[M01 timeline](../exports/panel/M01-timeline.json) · [S01 API and device intervals](../exports/S01.json) · [Independent check](../second-reader.md) · [Input analysis](input.md)

Run `python3 scripts/openbind/profiling/input_report.py` at the repository root to rebuild these numbers and figures from the linked exports.
