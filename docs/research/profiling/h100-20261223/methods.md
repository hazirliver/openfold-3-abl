# Detailed findings and methods

[Start with the illustrated guide](README.md) · Updates 236 and 237 are the 16th and 17th timed batches after warm-up.

Rank 0 waited **7.59 seconds for input at update 236 and 0.15 seconds at 237** in the marked 384-token rerun. Both used two recycles. The loader was still preparing the multiple sequence alignment (MSA) at 236. At 237 it had finished collation more than three seconds early. **Test faster MSA preparation first.** A 20% cut in service time projects 651 ms per update, about 10% of elapsed time. That saving remains unmeasured.

[Download interactive ZIP](visuals/H100-offline.zip) · [Visual briefing](visuals/H100-profiling.pdf) · [Download the guide figures](visuals/H100-plots.zip) · [Report index](index.md)

Extract the ZIP and open **H100-profiling.html** in a browser to search the CPU flamegraphs, filter 269 kernel measurements and explore all 76 figures offline. [HTML source](visuals/H100-profiling.html) · [Counter CSV](exports/counters.csv)

![Aligned host timeline](figures/ranks.svg)

The [pilot](second-reader.md) took 14.99 and 4.79 seconds. [M01](results/M01.md) took 12.63 and 5.12 seconds. Rank 0 reached the first gradient reduction 8.13 seconds after its earliest peer at 236. Across 180 updates, the last rank had the longest input wait 117 times. The delayed rank changed. A peer can spend seconds in NCCL waiting for a late trainer. [Communication](reports/communication.md) and [payload evidence](reports/system.md) explain why a long collective is weak evidence of a slow interconnect.

![Host phases on the latest rank](figures/phases.svg)

The selected rank changes by update, so the bars total 6,753 ms versus 6,747 ms on the synchronized window. Unmarked host time is 335 ms. The [paired ready-batch test](results/R01-R02.md) cut 24 timed updates from 163.51 to 108.10 seconds. Preparing those batches took 105 seconds outside the timer. Including it made the diagnostic 49.59 seconds slower. Earlier delivery can matter, but moving work outside the window overstates the benefit.

## Where cuEq saved time

Across three ordered-GPU comparisons per backend, **cuEq throughput rose 11.63% over native** (11.22–12.11%) and **2.94% over stock Triton** (2.63–4.09%) at 384. The 83 updates with two or three recycles contributed 117.1 of 144.9 seconds mean savings versus native. Host intervals can shift across boundaries. [Clean controls](reports/controls.md) give all 15 restarts and nine ratios.

[Five-update rank 0 traces](reports/nsys.md) showed 2,167 ms less GPU work per update than native. Attention groups accounted for 1,177 ms and multiplication 517 ms. Explicit copies barely changed. The unassigned difference was 597 ms and NCCL moved in the opposite direction. Recomputed kernels saved 487 ms within those categories. Against stock Triton, which retains native training multiplication, the corresponding attention and multiplication differences were 139 and 513 ms. GPU work includes overlap and cannot be added to host savings.

## The 640 and 768 tie disappeared

On identical ordered GPUs within each pair, 768 took **29.3% longer** (29.0–29.3%). Low-recycle and high-recycle updates added 267.8 and 260.1 seconds on average. The historical 640 run was unusually slow. D1 shared no GPU identities with that run. The original cause remains unresolved.

![Crops and recycles](figures/recycles.svg)

| cuEq crop | s/update | Crops/s | Valid tokens/s | p50 / p95 s | Peak GiB/GPU | Padding |
|---|---:|---:|---:|---:|---:|---:|
| 384 | 6.915 | 1.157 | 397.1 | 5.61 / 12.59 | 24.20 | 10.6% |
| 640 | 10.030 | 0.798 | 398.7 | 9.55 / 15.47 | 43.15 | 21.9% |
| 768 | 12.966 | 0.617 | 347.5 | 12.99 / 15.54 | 59.74 | 26.7% |

Each row is the median-duration restart. Eight ranks resumed the verified OpenBind-0 step-200 state, warmed through 220 and timed 221–400. Rates use the longest rank’s whole interval. Cadence percentiles use individual host intervals. Same inputs and seed limit generalization. The ranges above span the three pairs.

At 768, rank 0 GPU busy time rose from 8.38 to 11.47 seconds per update versus 640 while input in gaps stayed near 0.12 seconds. The stock cuEq wrapper counts agreed at 236. Rank 2 saw 14,388 versus 6,826 atoms at 244. [Allocation stacks](reports/memory.md) attributed at least 22.36 GiB to smooth lDDT sites at the 768 peak. [Draw dimensions](reports/draws.md) explain why valid tokens alone miss this change.

![HBM throughput by kernel](figures/util-N02.svg)

[Seven traces](reports/utilization.md) measured busy time. [Isolated counters](reports/ncu.md) covered 269 launches. Symbol and grid/block matches span 38.5–50.8% of non-NCCL kernel work by trace. The 768 attention backward launch reached 12.5% occupancy, 27.5% SM throughput and 3.8% HBM throughput. Gated multiplication reached 75.8% HBM. These are leads for testing. A compute or bandwidth limit remains unresolved for many kernels.

## Three ranked experiments

| Target | Observed ms | Projected ms saved | Ceiling ms | Amdahl limit |
|---|---:|---:|---:|---:|
| MSA 384 | 1,824 | 329–807 | 1,892 | 1.39× |
| Structure 384 | 46 | 168–408 | 1,393 | 1.26× |
| Attention backward 768 | 1,501 | 150–375 | 1,501 | 1.12× |

The first two observations measure input wait overlapping that worker phase on the latest rank. The [queue model](reports/input.md) also propagates earlier batches, so service changes can help later updates. The last observation is rank 0 solo kernel time during five profiled updates. Projections assume 10–25% shorter service or kernel duration. Limits use 1 / (1 − exposed share), with complete removal in the model against 6,747 ms or full criticality against 13,891 ms in S05. Real savings could be zero. Do not add these rows.

1. **Reduce MSA decoding at 384.** At `base_of3.py:346`, test indexed reads of the same serialized arrays. [CPU replay](results/I01.md) spent 5.26 seconds loading arrays at 236. Check order, features, RNG and gradients. Reject if lower service time leaves last arrivals and full wall time unchanged.
2. **Reduce structure preparation at 384.** At `base_of3.py:332`, isolate deterministic structure preparation from random cropping. Preserve atom order, conformers and masks. Reject if cache cost or queue feedback erases the projected benefit. Only 46 ms directly overlapped current waits, making this particularly sensitive to prefetch assumptions.
3. **Test attention backward scheduling at 768.** Start at `attention.py:743` with the [captured call](results/N02.md). Keep precision, masks, biases and gradients fixed. Track registers and eligible warps. Reject if isolated latency falls without less exposed time on the late rank. For a 768-only workload, prioritize this test.

Require three alternating matched restarts with synchronized endpoints and all preparation costs for each decision. No optimization or model change was included here.

[Report and result index](index.md) · [Independent check](independent.md) · [Run index](run-index.csv) · [Evidence and failures](reports/evidence.md) · [Rebuild](../../../../scripts/openbind/profiling/README.md)

The study used 105.16 H100-hours. [A second worker](exports/archive.json) verified 4,513 regular files (112.10 GiB) and 19 symbolic links with no mismatches. Raw traces and tensor captures remain private.
