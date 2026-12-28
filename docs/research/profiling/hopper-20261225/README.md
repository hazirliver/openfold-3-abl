# Hopper experiments · 25–27 December 2026

[Campaign review](../../hopper-review-20261228.md) · [Matched scorecard](scorecard.html) · [Comparison dashboard](dashboard.html) · [Power and activity](power-activity.md) · [Run log](../../hopper-plan.md)

Use the [throughput comparison](tpf-progress.md) for whole updates against TurboPairFormer. The following measurements isolate one operator.

## H100 triangle attention · matched operator replays

Each job reused one real differentiable cuEq call from update 236 with its incoming gradient. Each provider ran on the same H100 within a row. Four warmup pairs preceded 20 alternating pairs. The table reports median CUDA event milliseconds for forward, backward and total separately, then the median of paired total-time ratios. Host submission gaps can affect these intervals. The numerical columns give relative L2 drift from cuEq. The gradient column takes the maximum across Q, K, V and shared bias. The archived cuEq forward matched exactly.

| Tokens | Capture → replay | cuEq F | cuEq B | cuEq total | TPF F | TPF B | TPF total | Speedup | Output | Worst gradient |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [384](attention-384.json) | 8137 → 8935 | 0.726 | 2.028 | 2.754 | 0.501 | 1.176 | 1.676 | 1.64× | 0.0055% | 1.292% |
| [640](attention-640.json) | 8192 → 8942 | 2.254 | 8.167 | 10.425 | 1.583 | 4.596 | 6.179 | 1.68× | 0.0053% | 1.144% |
| [768](attention-768.json) | 8138 → 8943 | 3.657 | 13.649 | 17.309 | 2.497 | 8.034 | 10.536 | 1.64× | 0.0054% | 1.182% |

### Longest device launch per direction

Durations come from a separate single Nsight Systems replay. Nsight Compute supplied the counters, joined by launch order and geometry. Tensor and HBM columns refer to the respective sustained peaks. Occupancy is active warps relative to the hardware maximum. Local loads and stores are instruction counts and can have causes other than register spills.

| Tokens | Arm | Phase | Symbol | µs | SM % | Tensor % | HBM % | Occupancy % | Registers/thread | Local loads | Local stores |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | cuEq | forward | `cudnn_sm80_fprop_sdpa_fp16_64x64xD` | 372.8 | 48.8 | 12.0 | 12.2 | 18.4 | 166 | 0 | 0 |
| 384 | cuEq | backward | `cudnn_sm80_bprop_fmha_fp16_64x64xD` | 1666.8 | 27.8 | 8.2 | 6.7 | 12.5 | 189 | 0 | 0 |
| 384 | TPF | forward | `turbopairformer_triangle_forward_tma_kernel` | 315.2 | 66.8 | 11.9 | 17.2 | 30.3 | 96 | 0 | 0 |
| 384 | TPF | backward | `turbopairformer_sr_leaf_kernel` | 903.3 | 49.7 | 10.6 | 18.9 | 24.3 | 128 | 1,105,920 | 92,160 |
| 640 | cuEq | forward | `cudnn_sm80_fprop_sdpa_fp16_64x64xD` | 1624.1 | 48.4 | 12.6 | 8.0 | 18.6 | 166 | 0 | 0 |
| 640 | cuEq | backward | `cudnn_sm80_bprop_fmha_fp16_64x64xD` | 7375.3 | 27.7 | 8.4 | 4.4 | 12.5 | 189 | 0 | 0 |
| 640 | TPF | forward | `turbopairformer_triangle_forward_tma_kernel` | 1244.1 | 73.6 | 13.8 | 12.6 | 30.8 | 96 | 0 | 0 |
| 640 | TPF | backward | `turbopairformer_sr_leaf_kernel` | 3812.8 | 52.9 | 11.7 | 18.5 | 24.7 | 128 | 5,120,000 | 256,000 |
| 768 | cuEq | forward | `cudnn_sm80_fprop_sdpa_fp16_64x64xD` | 2844.8 | 47.5 | 12.6 | 6.6 | 18.6 | 166 | 0 | 0 |
| 768 | cuEq | backward | `cudnn_sm80_bprop_fmha_fp16_64x64xD` | 12698.9 | 27.5 | 8.5 | 3.8 | 12.5 | 189 | 0 | 0 |
| 768 | TPF | forward | `turbopairformer_triangle_forward_tma_kernel` | 2095.7 | 74.7 | 14.2 | 10.9 | 30.9 | 96 | 0 | 0 |
| 768 | TPF | backward | `turbopairformer_sr_leaf_kernel` | 1972.5 | 52.0 | 11.6 | 17.2 | 24.5 | 128 | 2,580,480 | 107,520 |

The timings include provider-specific packing and layout handling inside the call. They exclude upstream projections and downstream gating. Only one captured input per crop was tested. Check both orientations, additional draws and clean whole-model timing before projecting training impact. See the [static instruction audit](../tpf-sass.md), [baseline](../hopper-baseline.md) and [run log](../../hopper-plan.md).
