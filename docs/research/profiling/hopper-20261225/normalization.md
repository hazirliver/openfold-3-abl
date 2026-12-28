# Pair normalization on H100

One captured FP32 input per crop from update 236. Each layout uses four warmup pairs followed by 20 alternating pairs. Both arms enable the originally detached input gradient. The candidate keeps PyTorch backward and uses a [one-warp-per-row Triton forward](../../../../scripts/openbind/profiling/pair_norm.py).

| Tokens | Input / incoming gradient | Native → candidate forward µs | Forward ratio | Backward change µs | Full ratio | Wins / 20 | Useful TB/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| [384](pair-norm-384.json) | dense / dense | 237.1 → 120.3 | 1.984× | +36.0 | 1.217× | 20 | 1.25 |
| [384](pair-norm-384.json) | swapped / swapped | 306.6 → 135.2 | 2.247× | +45.5 | 1.233× | 19 | 1.12 |
| [384](pair-norm-384.json) | swapped / dense | 305.5 → 137.1 | 2.199× | +49.1 | 1.245× | 19 | 1.10 |
| [640](pair-norm-640.json) | dense / dense | 623.0 → 219.8 | 2.816× | -0.1 | 1.538× | 20 | 1.91 |
| [640](pair-norm-640.json) | swapped / swapped | 806.6 → 240.3 | 3.354× | +0.2 | 1.500× | 20 | 1.75 |
| [640](pair-norm-640.json) | swapped / dense | 805.9 → 236.8 | 3.402× | +0.9 | 1.603× | 20 | 1.77 |
| [768](pair-norm-768.json) | dense / dense | 879.5 → 283.0 | 3.111× | +0.6 | 1.592× | 20 | 2.13 |
| [768](pair-norm-768.json) | swapped / swapped | 1132.9 → 294.2 | 3.836× | +0.3 | 1.548× | 20 | 2.05 |
| [768](pair-norm-768.json) | swapped / dense | 1132.1 → 290.7 | 3.886× | +1.1 | 1.662× | 20 | 2.08 |

Times are CUDA event medians and include any stream gaps from dispatch. Ratios use medians of per-pair native/candidate time. The backward change uses candidate minus native. Useful throughput counts one FP32 input read and output write per element, divided by median candidate forward time. L2, allocation, statistics, extra copies and actual HBM transactions can change the physical traffic. A swapped layout interchanges token axes. In the third layout the same upstream values were made contiguous outside timing.

## End-to-end hypothesis

Applying the dense forward ratio to the [original cuEq LayerNorm launch totals](pair-norm-scope.json) gives about 65, 230 and 347 ms/update at 384, 640 and 768 if fully exposed. That estimate excludes the transposed-copy benefit, backward differences, changed backend, input overlap and host costs. Use a fresh hybrid control to measure the actual difference.

## Numerical checks

Stock forward matched each capture exactly. Maximum relative L2 error across the three captures and all gradients was 3.44e−7. The [synthetic checkpoint replay](pair-dispatch.json) also exercises BF16 inputs, with a maximum relative L2 gap of 1.25e−5. The [768-token prefix](pair-norm-768-smoke.json) matched all 40 draws. The first batch logged 492 specialized calls. The prefix verifies routing and schedule. It cannot establish training equivalence.

## Fusing BF16 reads and writes

[Job 9211](pair-layout-768.json) counted 468 BF16 normalization calls in the first update across the 48 trunk and four MSA blocks. Of those, 156 had transposed input. All 24 calls in the confidence blocks used FP32. The control below casts both sides of the previous Triton forward. The [direct kernel](../../../../scripts/openbind/profiling/pair_norm_bf16.py) loads BF16, computes in FP32 and stores BF16. Native backward expands the saved BF16 input.

Paired median savings in microseconds. Positive values favor direct BF16. Total covers one gradient-enabled forward and its backward. No-grad is a separate measurement.

| Tokens | Input / incoming gradient | No-grad | Forward | Backward | Total | Total ratio | Wins / 20 |
|---:|---|---:|---:|---:|---:|---:|---:|
| [384](pair-bf16-384.json) | dense / dense | +82.5 | +93.3 | -116.3 | -23.2 | 0.953× | 0 |
| [384](pair-bf16-384.json) | swapped / swapped | +82.8 | +86.8 | -8.8 | +79.6 | 1.152× | 20 |
| [384](pair-bf16-384.json) | swapped / dense | +78.6 | +84.8 | -61.7 | +21.4 | 1.041× | 20 |
| [640](pair-bf16-640.json) | dense / dense | +288.7 | +305.6 | -169.2 | +135.7 | 1.126× | 20 |
| [640](pair-bf16-640.json) | swapped / swapped | +293.2 | +308.3 | +123.5 | +432.0 | 1.375× | 20 |
| [640](pair-bf16-640.json) | swapped / dense | +295.6 | +309.2 | -21.5 | +286.8 | 1.257× | 20 |
| [768](pair-bf16-768.json) | dense / dense | +422.0 | +448.0 | -232.5 | +215.1 | 1.144× | 20 |
| [768](pair-bf16-768.json) | swapped / swapped | +420.3 | +441.4 | +165.2 | +606.5 | 1.376× | 20 |
| [768](pair-bf16-768.json) | swapped / dense | +422.9 | +441.9 | -34.2 | +406.9 | 1.262× | 20 |

All three captures recovered the original input and upstream gradient after conversion to BF16 and back. All outputs, input gradients and affine gradients matched the cast-based kernel bitwise in every layout. The earlier change from native LayerNorm to the FP32 kernel can still affect rounding.

**Incremental estimate over the cast-based kernel.** With all savings exposed, 31–34 ms at 384, 141–148 ms at 640, 206–216 ms at 768. Apply two dense sites and one swapped site in each of 52 blocks. Count 254/180 no-grad passes per update at training seed 42, one extra forward for checkpointing, and one forward-plus-backward. The endpoints vary the assumed gradient layout at the swapped site. This assumes the measured 768 layouts at other crops, representative activation values and the same checkpoint behavior. It excludes the FP32 confidence path. Host submission, input waits and overlap can change the result.

## Reading BF16 directly in backward

The [two Triton kernels](../../../../scripts/openbind/profiling/pair_norm_grad.py) reuse the direct BF16 forward. They accumulate statistics in FP32, assign each group a private slice of a 2 MiB temporary array, then reduce the parameter gradients in a fixed order. The control upcasts the input and incoming gradient, runs native FP32 backward and casts the input gradient back to BF16. Each sample times one call including the backward pass. The input was originally detached and is enabled for this replay.

| Tokens | Input / incoming gradient | Backward µs, control → candidate | Total saved µs | Total speedup | Wins / 20 | Payload TB/s |
|---:|---|---:|---:|---:|---:|---:|
| [384](pair-grad-384.json) | dense / dense | 420.0 → 158.4 | 264.9 | 2.156× | 20 | 0.71 |
| [384](pair-grad-384.json) | swapped / swapped | 441.7 → 150.8 | 285.6 | 2.252× | 20 | 0.75 |
| [384](pair-grad-384.json) | swapped / dense | 428.9 → 147.6 | 282.2 | 2.269× | 20 | 0.77 |
| [640](pair-grad-640.json) | dense / dense | 955.3 → 181.2 | 774.7 | 3.577× | 20 | 1.74 |
| [640](pair-grad-640.json) | swapped / swapped | 1028.4 → 186.7 | 840.9 | 3.647× | 20 | 1.68 |
| [640](pair-grad-640.json) | swapped / dense | 1040.5 → 237.8 | 802.5 | 3.121× | 20 | 1.32 |
| [768](pair-grad-768.json) | dense / dense | 1333.6 → 205.0 | 1127.3 | 4.142× | 20 | 2.21 |
| [768](pair-grad-768.json) | swapped / swapped | 1443.6 → 203.8 | 1239.7 | 4.411× | 20 | 2.22 |
| [768](pair-grad-768.json) | swapped / dense | 1388.7 → 200.7 | 1186.7 | 4.281× | 20 | 2.26 |

Won 180/180 pairs. All forward outputs were bitwise equal. Worst relative L2 differences were 1.63e-05 for the input gradient and 3.50e-07 across the two affine gradients. Diagnostic limits were 1e−4 and 1e−5 respectively. Payload counts only two BF16 reads and one write per element. Hardware counters are needed to estimate actual HBM traffic.

**Incremental estimate over direct BF16 forward.** Summing paired backward savings for 104 dense and 52 swapped calls gives 42–43 ms at 384, 122–124 ms at 640, 179–182 ms at 768. This assumes an exposed critical path and the same layout mix on all ranks. The captured upstream gradient does not represent every live call. Compare against native backward using the actual gradient and saved statistics on all five prefix updates.

## Where the backward time went

[Job 9254](norm-counters-768.json) used one dense 768-token tensor from capture 8181. Both arms used the same BF16 forward. The control used native FP32 backward with casts. The candidate read BF16 directly and accumulated in FP32. The clean CUDA events are independent of the profiler runs.

| Per call | Control | Candidate |
|---|---:|---:|
| Clean backward median | 1.334 ms | 0.196 ms |
| Clean forward + backward median | 1.484 ms | 0.345 ms |
| Forward HBM traffic | 306 MB | 301 MB |
| Backward HBM traffic | 2,892 MB | 469 MB |
| Backward L2 traffic | 4,461 MB | 701 MB |
| Backward kernels | 7 | 2 |

Median paired speedup was 4.31× including forward. Backward moved 83.8% fewer bytes through HBM and 84.3% fewer through L2. Casting the input, incoming gradient and outgoing gradient alone cost 1,335 MB on the control. Combining input gradients with partial reductions removed a second large read. Two 4-byte zero fills are counted separately from the control kernels.

Nsight Compute measured 76.06% of peak sustained HBM bandwidth in the new main kernel with 57.32% active warps. The last reduction reached only 13.2% of peak bandwidth but took just 4 µs in Nsight Systems. Further work on that reduction has little room to help. Both forward kernels reached about 80.5% of peak HBM. One application pass per arm left clocks and caches unmanaged. These measurements apply only to the dense replay. The training test must include transposed and reused tensors, dispatch costs and time already hidden by other work.

## The first backward failed on live gradients

[Job 9255](pair-grad-768-rejected-9255.json) failed the numerical gate. All 6,240 calls were compared and finite. Five rank-updates out of 40 exceeded 1e−4 input-gradient relative L2, reaching 1.624e−4. Weight and bias stayed below 1e−5. Maximum absolute input error was 5.96e−8. The isolated replay did not predict these failures. All incoming gradients were dense, with 4,160 dense and 2,080 transposed inputs. The failure came before final prefix verification, so no replay pass or training gain is attributed to that version.

The revised implementation follows the reduction order in [PyTorch 2.10 vectorized LayerNorm backward](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L438-L545) and [warp reduction](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/block_reduce.cuh#L26-L31). The control build's H100 instructions round the four weighted products before summation, use ordered fused multiply-adds for the second moment and subtract the sum of weighted gradients last. The revision disables implicit contraction and requests only the intended fused operations. Matching the instruction sequence is a hypothesis until the original tests pass unchanged.

### Corrected ordering on H100

[Job 9265](pair-grad-768-ordered.json) restored bitwise input-gradient agreement in all three 768-token layouts. Outputs were also bitwise equal. Maximum weight and bias relative errors were 2.37e−7 and 1.50e−7 or less. All 60 measured timing pairs favored the corrected kernel. Backward medians fell from 1.335 to 0.194 ms for dense input and from 1.390 to 0.189 ms for transposed input with a dense incoming gradient. Across the 104 and 52 respective live calls, summing the median paired savings gives **181 ms/update** before overlap. The counters above belong to the earlier version.

[Live prefix 9269](pair-grad-768-smoke.json) passed on all eight ranks. Each of 6,240 calls compared the input, weight and bias gradients against native backward using the same saved values. Both maximum absolute and relative input errors were zero on every rank and update. Weight and bias maxima were 4.293e−6 and 6.942e−7 relative L2. All 40 draws matched. The largest training loss gap to archived cuEq was 0.001783, comparing different backends. The next training comparison must keep hybrid attention fixed and measure the cost of all three normalization changes together.
