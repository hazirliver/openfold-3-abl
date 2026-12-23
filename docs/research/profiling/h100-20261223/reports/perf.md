# CPU work and blocking on H100

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

[H01 · Loader CPU and scheduling](../results/H01.md) · [P01 · Linux perf process samples](../results/P01.md)

## H01 · Loader CPU and scheduling

The rank 0 loader used 17.318 CPU seconds during 17.397 seconds of feature work at 236 while the trainer waited 7.782 seconds and used only 68 ms of CPU.

Was the trainer busy, blocked or waiting to be scheduled? The team resumed the full step-200 state on eight H100s with stock cuEq, crop 384, BF16 mixed precision and one loader worker per rank. H01 covers rank 0 in update window **232–238**. All eight ranks passed the prefix check through update 244. The reference runs A1 and M01 continued through 400.

Over 233–237, the longest rank took **33.363 s** in H01, 34.684 s in [A1](../exports/first/A1.json) without instrumentation and 33.374 s in [M01](../exports/first/M01.json) with markers. That gives -1.320 s (-3.8%) versus A1 and -0.03% versus M01. These single comparisons across placements include run variance. They cannot isolate collector cost. These are host callback intervals, with no per-update GPU barrier.

Peak allocation per GPU was 24.197 GiB versus 24.197 GiB in A1. Peak reservation was 24.990 versus 24.990 GiB. These peaks cover different run lengths and exclude profiler host memory. Rank 0 logged the same 496 cuEq attention and 432 multiplication wrapper calls as M01 on 236. Wrapper counts alone cannot identify device dispatch.

![Rank 0 producer and consumer wall times](../figures/H01.svg)

| Update | Rank 0 process and phase | Wall ms | CPU ms | Run queue ms | Read chars |
|---|---|---:|---:|---:|---:|
| 236 | trainer · wait | 7,782.381 | 67.804 | 0.111 | 89,132 |
| 236 | trainer · backward | 2,020.057 | 2,020.191 | 0.000 | 997 |
| 236 | trainer · sync and average | 156.131 | 156.494 | 0.056 | 485 |
| 237 | trainer · wait | 98.988 | 53.399 | 0.124 | 87,314 |
| 237 | trainer · backward | 1,596.163 | 1,598.071 | 0.000 | 901 |
| 237 | trainer · sync and average | 525.482 | 526.342 | 0.011 | 549 |
| 236 | loader · features | 17,397.409 | 17,318.220 | 3.194 | 68,331,806 |
| 237 | loader · features | 1,840.543 | 1,910.670 | 0.221 | 2,873,419 |

The figures come from process CPU clocks, monotonic wall time, Linux scheduler statistics and I/O counters sampled around phase boundaries. CPU time includes process threads and can exceed wall time. Run queue delay covers only the process leader. The trainer spent very little time runnable but unscheduled. Its long wait fits blocking on the next batch. All eight measured phases recorded zero storage read bytes. Read characters include buffered reads and probe traffic. Neither counter rules out filesystem or cache effects.

### Timing of the handoff

Relative to the earliest preceding batch-end callback, rank 0 started producing 236 at -9.737 s. The multiple sequence alignment (MSA) stage took 11.977 s and collation ended at 7.688 s. The trainer received input at 7.909 s. Prefetch overlapped earlier updates, so the full loader duration cannot be recovered from 236.

Rank 0 reached the first gradient reduction last at 236, 8.286 s after the earliest peer. At 237 rank 0 had finished collation 3.219 s before the boundary. Rank 7 was last and the spread was 0.793 s. A matched replay that supplies the same features on time should cut the 236 wait and narrow this spread. If the spread persists, look for later compute skew.

Evidence **H01** · [window and dispatch](../exports/first/H01.json) · [rank timeline](../exports/panel/H01-timeline.json) · [Separate on-CPU samples](../results/P01.md)

## P01 · Linux perf process samples

The rank 0 loader incurred 2,755,666 page faults. Samples frequently landed in memory movement and page clearing during updates 232–238.

Which code was on CPU while the loader and trainer worked? The team resumed the full step-200 state on eight H100s with stock cuEq, crop 384, BF16 mixed precision and one loader worker per rank. P01 covers rank 0 in update window **232–238**. All eight ranks passed the prefix check through update 244. The reference runs A1 and M01 continued through 400.

Over 233–237, the longest rank took **35.486 s** in P01, 34.684 s in [A1](../exports/first/A1.json) without instrumentation and 33.374 s in [M01](../exports/first/M01.json) with markers. That gives +0.802 s (+2.3%) versus A1 and +6.33% versus M01. These single comparisons across placements include run variance. They cannot isolate collector cost. These are host callback intervals, with no per-update GPU barrier.

Peak allocation per GPU was 24.197 GiB versus 24.197 GiB in A1. Peak reservation was 24.990 versus 24.990 GiB. These peaks cover different run lengths and exclude profiler host memory. Rank 0 logged the same 496 cuEq attention and 432 multiplication wrapper calls as M01 on 236. Wrapper counts alone cannot identify device dispatch.

### Process counters and samples

Linux perf attached separately to the rank 0 trainer and loader with inheritance disabled. The trainer capture began after update 231 and ended after 238. The worker capture spanned fetches 232 through 238, including collation. Prefetch makes these different wall intervals. The initial worker PATH lacked perf. A private binary passed the smoke check before collection.

| Event | Trainer | Loader |
|---|---:|---:|
| Task clock (ms) | 45,073.61 | 27,061.21 |
| Context switches | 15,458 | 23,542 |
| CPU migrations | 175 | 39 |
| Page faults | 107,931 | 2,755,666 |
| Cycles | 147,484,268,829 | 87,252,064,682 |
| Instructions | 231,022,629,758 | 116,656,415,936 |
| Cache misses | 186,850,804 | 1,559,582,965 |
| Parsed stacks | 2,176 | 1,320 |
| Lost samples | 0 | 0 |

All exported counters reported 100% running time. The 49 Hz CPU clock samples used frame-pointer call graphs. Counts include only stacks parsed from the saved report. Symbol sanitization and incomplete unwinding reduce attribution. Extract the [offline viewer](../visuals/H100-offline.zip) and open the HTML to search every exported path. Or download the SVG and open locally to zoom. Width counts samples, height shows call depth. Left to right groups callers without time order. The export keeps repeated frames up to the recorded depth of 127. Names may be shortened to the first symbol token or marked unresolved. Repeats can reflect unwinding errors.

**Trainer** · [Interactive SVG](../figures/P01-trainer.svg) · [Folded stacks](../visuals/P01-trainer.folded) · [Speedscope](../visuals/P01-trainer.speedscope.json)

**Trainer** had 1,393 unresolved leaves (64.0%). The leading named leaves were `_PyEval_EvalFrameDefault` (115), `gc_collect_main` (41), `perf_iterate_ctx` (30).

**Loader** · [Interactive SVG](../figures/P01-worker.svg) · [Folded stacks](../visuals/P01-worker.folded) · [Speedscope](../visuals/P01-worker.speedscope.json)

**Worker** had 198 unresolved leaves (15.0%). The leading named leaves were `__memmove_avx512_unaligned_erms` (185), `clear_page_erms` (135), `do_user_addr_fault` (101).

The worker took 13.091 s to prepare multiple sequence alignment (MSA) features on 236. The trainer waited 8.422 s for that batch. Whole-window samples cannot assign the faults to one step or distinguish major from minor faults. Page faults and cache misses alone do not establish storage stalls. [H01](../results/H01.md) measures CPU time and scheduler waits separately. Test the memory-traffic explanation by replaying the same feature draw and comparing per-stage faults, bytes and CPU time.

Evidence **P01** · [window and dispatch](../exports/first/P01.json) · [rank timeline](../exports/panel/P01-timeline.json) · [collector export](../exports/details/P01.json)

## Rebuild from saved exports

Run `python3 scripts/openbind/profiling/host_reports.py` at the repository root. The generator reads the linked JSON exports and requires only Python’s standard library.
