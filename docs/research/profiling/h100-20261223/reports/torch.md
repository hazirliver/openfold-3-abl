# PyTorch profiler on H100

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

[T01 · PyTorch operator attribution](../results/T01.md)

## T01 · PyTorch operator attribution

The rank 0 trainer spent 8.648 s in the input wait at 236, and synchronous trace export and table rendering disrupted 237.

Which operators generated the device work? The team resumed the full step-200 state on eight H100s with stock cuEq, crop 384, BF16 mixed precision and one loader worker per rank. T01 covers rank 0 in update window **236**. All eight ranks passed the prefix check through update 244. The reference runs A1 and M01 continued through 400.

Over 233–237, the longest rank took **228.865 s** in T01, 34.684 s in [A1](../exports/first/A1.json) without instrumentation and 33.374 s in [M01](../exports/first/M01.json) with markers. That gives +194.181 s (+559.9%) versus A1 and +585.77% versus M01. These single comparisons across placements include run variance. They cannot isolate collector cost. These are host callback intervals, with no per-update GPU barrier.

Peak allocation per GPU was 24.197 GiB versus 24.197 GiB in A1. Peak reservation was 24.990 versus 24.990 GiB. These peaks cover different run lengths and exclude profiler host memory. Rank 0 logged the same 496 cuEq attention and 432 multiplication wrapper calls as M01 on 236. Wrapper counts alone cannot identify device dispatch.

The profiler ran in training mode for update 236 only. The 236 host window was 15.879 s versus 14.705 s in A1. The callback then stopped the profiler, exported the Chrome trace and rendered four tables before the trainer could proceed. The cumulative longest-rank clock jumped 197.784 s at 237. That increment includes normal work and cannot isolate rendering. Use 233–237 above to see the disruption. Exclude this run from speed estimates.

### Selected operators at 236

![ATen operators by self CUDA time](../figures/T01.svg)

| Operator or range | Calls | Self CPU ms | Inclusive CPU ms | Self CUDA ms | Inclusive CUDA ms |
|---|---:|---:|---:|---:|---:|
| `aten::copy_` | 41,286 | 158.107 | 454.348 | 659.348 | 659.396 |
| `aten::mm` | 19,788 | 459.372 | 809.420 | 410.403 | 497.138 |
| `aten::mul` | 13,230 | 121.215 | 191.700 | 408.099 | 408.101 |
| `aten::native_layer_norm` | 4,725 | 71.553 | 146.298 | 388.026 | 406.463 |
| `aten::add` | 7,691 | 55.837 | 93.760 | 165.569 | 165.569 |
| `aten::add_` | 11,596 | 33.945 | 68.684 | 115.473 | 115.473 |
| `aten::native_layer_norm_backward` | 567 | 7.324 | 37.107 | 72.551 | 84.488 |
| `aten::item` | 14,301 | 7.515 | 636.971 | 0.000 | 13.944 |
| `aten::_local_scalar_dense` | 14,301 | 14.933 | 629.455 | 13.944 | 13.944 |
| `cudaLaunchKernel` | 144,415 | 741.223 | 745.789 | 0.001 | 0.004 |
| `cudaStreamSynchronize` | 8,426 | 624.211 | 624.213 | 0.000 | 0.000 |
| `u236/r0/c-1/grad/wait` | 1 | 8,646.000 | 8,648.000 | 0.000 | 0.002 |

The table converts rounded profiler output to milliseconds. CPU ranges include waiting. CUDA entries describe attributed device work and can overlap. Nested operators such as `item` and `_local_scalar_dense` share work. The chart excludes nested phase ranges. No separate event-loss count, per-operator shape grouping or stack collection is available in this pass.

Copies lead among the exported ATen self CUDA entries. A copy operator can issue a conversion kernel, and its call count does not equal the number of CUDA memcpy records. The scalar reads are consistent with several callers, including the parameter participation check in `grad_manager.py`. [S01](../results/S01.md) narrows the scope to 4,148 small device-to-host copies during averaging at 236. Test the branch by matching each scalar launch to its source and measuring only time exposed on the last rank. Use a shorter capture or defer rendering before repeating this comparison.

Evidence **T01** · [window and dispatch](../exports/first/T01.json) · [rank timeline](../exports/panel/T01-timeline.json) · [collector export](../exports/details/T01.json) · [Activity record comparison](../results/U01.md)

## Rebuild from saved exports

Run `python3 scripts/openbind/profiling/host_reports.py` at the repository root. The generator reads the linked JSON exports and requires only Python’s standard library.
