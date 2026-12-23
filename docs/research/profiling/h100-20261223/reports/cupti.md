# CUPTI and Nsight Systems on H100

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

[U01 · CUPTI launch reconciliation](../results/U01.md)

## U01 · CUPTI launch reconciliation

Standalone CUPTI and Nsight Systems matched on **all kernel, copy and memset totals** across updates 236–237, but markers explained only 3.9% of copied bytes.

Can separate captures reconcile GPU work at 236 and 237? The team resumed the full step-200 state on eight H100s with stock cuEq, crop 384, BF16 mixed precision and one loader worker per rank. U01 covers rank 0 in update window **236–237**. All eight ranks passed the prefix check through update 244. The reference runs A1 and M01 continued through 400.

Over 233–237, the longest rank took **36.520 s** in U01, 34.684 s in [A1](../exports/first/A1.json) without instrumentation and 33.374 s in [M01](../exports/first/M01.json) with markers. That gives +1.836 s (+5.3%) versus A1 and +9.43% versus M01. These single comparisons across placements include run variance. They cannot isolate collector cost. These are host callback intervals, with no per-update GPU barrier.

Peak allocation per GPU was 24.197 GiB versus 24.197 GiB in A1. Peak reservation was 24.990 versus 24.990 GiB. These peaks cover different run lengths and exclude profiler host memory. Rank 0 logged the same 496 cuEq attention and 432 multiplication wrapper calls as M01 on 236. Wrapper counts alone cannot identify device dispatch.

### Whole capture

Both exports give these totals for rank 0, including work outside phase tags.

| Activity | Records in each export | Bytes in each export |
|---|---:|---:|
| Kernels including NCCL | 343,918 | — |
| Copies | 37,971 | 170,480,509,070 |
| Memsets | 20,314 | 2,651,340 |

The copy totals also match by direction. Host to device accounted for 114,778,759 bytes, device to host for 133,169 and device to device for 170,365,597,142. These are CUDA copy payloads, only one component of total memory traffic.

S01 counts activities intersecting each EMA-to-EMA window and bytes from operations that began within it. U01 counts records in its callback-bounded capture. An operation crossing a boundary could contribute two intersections. The observed agreement checks totals, without proving a one-to-one correspondence of individual events.

### Which launches have matching phase tags?

![Fraction covered by phase tags](../figures/U01.svg)

Each row shows matching values from [U01](../exports/details/U01.json) and [S01](../exports/S01.json). The join uses U01 external IDs and S01 innermost same-thread NVTX ranges at API entry. Kernel counts include 6 NCCL launches per update. Copy directions are combined. Untagged activity stays outside the comparison.

| Update | Kernels | Copies | Bytes copied | Memsets | Bytes set |
|---|---:|---:|---:|---:|---:|
| 236 | 122,913 | 9,821 | 3,605,592,737 | 6,377 | 891,948 |
| 237 | 122,927 | 9,821 | 3,061,807,201 | 6,301 | 854,732 |

There were only 14 more tagged launches at 237 even though rank 0 waited 8.042 s for input at 236 and 0.104 s at 237. Tagged copy volume fell by 543,785,536 bytes. Counts alone do not measure kernel duration. [S01](../results/S01.md) shows how much of the gap coincided with device activity.

### Coverage and latency

The standalone Activity API collector used CUDA 13.0 headers and CUPTI API version 130001. The initial Python binding was unavailable. The native collector flushed 47 buffers with 373,979,904 payload bytes, zero drops, truncations or parse errors. S01 has no exported drop count. Both collectors depend on NVIDIA activity tracing.

Across U01, 4,149,103 runtime and 1,195,405 driver records were available. API correlation IDs linked all 402,203 GPU records (343,918 kernels, 37,971 copies, 20,314 memsets). The private stream index separates device, context and stream. Only 278,160 (69.2%) GPU records had a phase. 163,813,109,132 of 170,480,509,070 copy bytes lacked a tag. Calls outside ranges and other issuing threads can escape phase attribution. Do not assign those bytes to triangles.

| API entry to device start | Records | p50 µs | p95 µs |
|---|---:|---:|---:|
| Runtime → kernel | 301,952 | 6.935 | 19,813.041 |
| Driver → kernel | 41,966 | 82.202 | 23,972.827 |
| Runtime → copy | 37,971 | 7.036 | 16.850 |
| Runtime → memset | 20,314 | 524.831 | 39,667.114 |

These delays include API execution and queued work. They overlap and cannot be summed into a time saving. To narrow the remaining gap, propagate phase context to autograd threads and repeat the byte reconciliation before testing a copy reduction.

Evidence **U01** · [window and dispatch](../exports/first/U01.json) · [rank timeline](../exports/panel/U01-timeline.json) · [collector export](../exports/details/U01.json) · [Collector schema](../../../../../scripts/openbind/profiling/cupti.md)

## Rebuild from saved exports

Run `python3 scripts/openbind/profiling/host_reports.py` at the repository root. The generator reads the linked JSON exports and requires only Python’s standard library.
