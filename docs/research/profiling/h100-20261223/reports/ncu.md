# Nsight Compute · Captured H100 calls at 384 and 768

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

One cuDNN triangle attention backward launch took **1,682.878 µs at 384** and **12,723.987 µs at 768**. Both reached about 12% occupancy. This is the clearest isolated kernel to investigate at the larger crop. It cannot explain the 384 input stall.

## How did the isolated calls scale?

![Single-launch counters and isolated timing by crop and direction](../figures/ncu.svg)

Each column sums ordinary kernel durations within one captured call from update 236 on rank 0. Ratios compare two noisy single invocations on different shapes. They cannot predict the 640 to 768 step difference.

| Call | 384 work µs | 768 work µs | Ratio |
|---|---:|---:|---:|
| Attention forward | 554.143 | 3,518.131 | 6.35× |
| Attention backward | 2,041.982 | 14,078.542 | 6.89× |
| Multiplication forward | 266.207 | 1,034.844 | 3.89× |
| Multiplication backward | 1,117.308 | 4,152.497 | 3.72× |

At crop 384, [S01](../exports/S01.json) recorded the following rank 0 solo times on 236, across all matching shapes and sites. Vectorized layer norm 388.55 ms (4,702 records), cuDNN attention backward 199.44 ms (120 records), cuDNN attention forward 177.43 ms (480 records). Solo time excludes other GPU activity on this rank. It can still overlap host work or a slower rank.

At crop 768, [S05](../exports/S05.json) recorded the following rank 0 solo times on 236, across all matching shapes and sites. Vectorized layer norm 1,233.76 ms (4,702 records), cuDNN attention backward 1,509.92 ms (120 records), cuDNN attention forward 1,356.02 ms (480 records). Solo time excludes other GPU activity on this rank. It can still overlap host work or a slower rank.

## What do the counters suggest?

The longest kernel in each direction is shown, plus the largest gated dual GEMM for multiplication backward. The ordinal identifies the launch in each linked export. Timing comes from ordinary isolated execution. Counter replay measures tensor pipe activity and HBM throughput relative to sustained peak, active warp occupancy and decimal megabytes transferred.

| Note | Launch | µs | Tensor % | HBM % | Occupancy % | HBM MB |
|---|---|---:|---:|---:|---:|---:|
| [N01](../results/N01.md) | cuDNN SDPA forward #6 | 375.136 | 12.01 | 12.09 | 18.41 | 152.7 |
| [N01](../results/N01.md) | cuDNN FMHA backward #19 | 1,682.878 | 8.21 | 6.64 | 12.47 | 374.2 |
| [N01](../results/N01.md) | Gated dual GEMM forward #3 | 83.039 | 25.48 | 49.63 | 18.04 | 134.2 |
| [N01](../results/N01.md) | Batched copy backward #25 | 170.623 | 0.03 | 24.74 | 71.66 | 143.9 |
| [N01](../results/N01.md) | Gated dual GEMM backward #26 | 164.672 | 12.35 | 51.91 | 12.19 | 285.9 |
| [N02](../results/N02.md) | cuDNN SDPA forward #6 | 2,846.422 | 12.57 | 6.61 | 18.62 | 630.5 |
| [N02](../results/N02.md) | cuDNN FMHA backward #19 | 12,723.987 | 8.48 | 3.77 | 12.49 | 1,593.5 |
| [N02](../results/N02.md) | Gated dual GEMM forward #3 | 357.438 | 22.90 | 75.79 | 24.01 | 899.2 |
| [N02](../results/N02.md) | Batched copy backward #25 | 666.078 | 0.01 | 29.20 | 72.19 | 661.4 |
| [N02](../results/N02.md) | Gated dual GEMM backward #26 | 626.653 | 12.92 | 57.68 | 12.26 | 1,196.9 |
| [N03](../results/N03.md) | Layer norm forward #0 | 11.232 | 2.83 | 7.39 | 61.75 | 3.3 |
| [N03](../results/N03.md) | Input gradient backward #1 | 6.464 | 3.38 | 24.59 | 79.34 | 6.6 |
| [N04](../results/N04.md) | Layer norm forward #0 | 223.327 | 3.88 | 18.70 | 65.31 | 137.0 |
| [N04](../results/N04.md) | GammaBetaBackwardCUDAKerne backward #1 | 58.912 | 0.06 | 86.30 | 45.48 | 157.9 |
| [N05](../results/N05.md) | Layer norm forward #0 | 893.277 | 3.92 | 20.50 | 65.56 | 593.3 |
| [N05](../results/N05.md) | GammaBetaBackwardCUDAKerne backward #1 | 212.735 | 0.07 | 88.78 | 47.16 | 618.8 |

**Attention.** The cuDNN forward and backward symbols carry the same `sm80` designation at both sizes. The main backward launch used 189 registers per thread at 384 and 189 at 768. Low HBM throughput alongside low tensor activity makes a pure HBM bandwidth limit unlikely. Check dependency and occupancy limits by comparing active warps and time on identical inputs. The dense forward products divided by measured HBM traffic give 189.9 and 367.9 nominal FLOP/byte. The [384](../results/N01.md) and [768](../results/N02.md) notes give assumptions and counter details.

**Multiplication.** The batched copy led backward at both sizes, close to the gated dual GEMM. The latter used 255 registers per thread on its largest 768 backward launch. Test layout and projection traffic separately. Attributing every copy to a particular tensor would require a more detailed memory trace.

**Layer normalization.** The [first normalization replay](../results/N03.md) used a 199 × 32 grid. Its kernel ID occurs across many shapes in training. For the [384 square grid](../results/N04.md), the leading forward launch took 223.327 µs with 18.70% HBM throughput. For the [768 square grid](../results/N05.md), the leading forward launch took 893.277 µs with 20.50% HBM throughput. The total live symbol time spans many sites and cannot be assigned to one call.

## How reliable is the comparison?

Each case replayed one captured rank 0 call from update 236 of a stock cuEq continuation on a single H100. Original arguments, tensor views, autocast state and incoming gradients were restored. [The replay](../../../../../scripts/openbind/profiling/isolate.py) required exact output equality to the capture and checked finite gradients. It compared two replay gradients with relative tolerance 0.02 and absolute tolerance 0.001. No full-model gradient equivalence follows.

[The worker job](../../../../../scripts/openbind/profiling/replay.sbatch) recorded timing with Nsight Systems after a warmup call. Nsight Compute 2025.3.1 then ran [kernel replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#kernel-replay) in a separate invocation. Each launch required **11 passes** with [cache flushing](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and no profiler clock control. Counters never ran on a distributed collective. The passes collect different counters and provide no timing replicates.

[The extractor](../../../../../scripts/openbind/profiling/counters.py) checked replay launch counts, ordinal and grid/block geometry against isolated Nsight Systems. It found each isolated symbol and geometry in the corresponding live trace. A match can occur at multiple call sites. Timing noise, cold-cache counter collection and unknown overlap prevent conversion into update speedups. The isolated process cannot measure disturbance to distributed training.

Run `python3 scripts/openbind/profiling/ncu_report.py` at the repository root to rebuild from the linked JSON files without a GPU.
