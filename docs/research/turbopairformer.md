# TurboPairFormer on OpenFold3 and H100

[Run the comparison](../../scripts/openbind/profiling/RERUN.md#turbopairformer-on-hopper) · [Layer test measurements](turbo-h100-layers.json)

**Use a dedicated Python 3.14 runtime for the expanded suite.** Keep Python 3.12 as the project's minimum version and keep the original control environment. The [package metadata](../../pyproject.toml) already supports 3.14 and the [compatibility workflow](../../.github/workflows/python-compat.yml) exercises it. Requiring 3.14 everywhere would exclude existing installations without improving the Hopper kernels.

## Implementation

The [OpenBind adapter](../../scripts/openbind/turbo.py) uses the authors’ standalone operators with the existing OF3 revision. The reference for every speed ratio is native PyTorch in the same environment. Select attention alone, multiplication alone or both. The unchanged operator uses native OF3. Forward methods are bound only on the training model's triangle modules. The adapter preserves the state dictionary, passes unscaled Q and separate additive mask and pair bias, and leaves gating and output projection in OF3. The multiplication facade uses the original OF3 module weights. In BF16 autocast an FP32 residual is cast to BF16 at the multiplication input. Unsupported tensor metadata falls back to stock. Inspect the first-batch dispatch table for actual coverage.

[TurboPairFormer 0.1.3.post1](https://pypi.org/project/turbopairformer/0.1.3.post1/) provides Hopper-specific triangle attention and triangle multiplicative update with autograd. H100 matches the target architecture. The [authors’ integration](https://github.com/RyanAIResearch/openfold3_triangle_kernel/blob/b0d1d1084d2f1829db5b4fb665ca2758e47b9287/docs/openfold3-integration.md) includes the model selector and fallback logic. It uses an earlier OF3 base and a separate CUDA 12.9 build. The standalone package targets Torch 2.10.0 with CUDA 12.8, as used in the pilot.

On 23 December 2026 all seven releases in the [PyPI file index](https://pypi.org/pypi/turbopairformer/json) had CPython 3.14 wheels only. The [source metadata](https://github.com/RyanAIResearch/openfold3_triangle_kernel/blob/feat/turbopairformer-pip-package/packages/turbopairformer/pyproject.toml) explicitly requires Python 3.14. A 3.12 port would need its own build and qualification.

## Qualification on 24 December 2026

The original wheel-only dry run failed on biotraj 1.2.2. Allowing source builds for that package and func-timeout 4.3.5 resolved the issue on both the development host and cluster. No pilot dependency pins changed. The separate runtime contains CPython 3.14.11, Torch 2.10.0+cu128, Triton 3.6.0, cuEquivariance 0.10.0 and TurboPairFormer 0.1.3.post1. The local RDKit import required libXrender, which was already available on the workers. Torch emitted a Python 3.14 TorchScript deprecation warning during imports.

The H100 test used masked BF16 inputs at 128 and 384 tokens, width 128, four attention heads and both orientations. For each case the five TurboPairFormer calls produced exactly equal results for the checked outputs and gradients. Comparing against native BF16, the worst relative L2 errors were 0.00654 for valid outputs, 0.00832 for input gradients and 0.00916 across the tested parameter gradients. The test used randomized weights and a broad smoke threshold on output and input errors. It does not establish a per-tensor acceptance limit, accuracy parity or training speed.

## Distributed checkpoint check

The separate runtime build, H100 layer test and eight-H100 training check completed with exit code 0. The combined path restored the existing step-200 checkpoint and all eight replay states. At crop 384 every one of the 40 samples over updates 201–205 matched the CPU audit, learning-rate schedule and recycle sequence. All rank losses and gradient norms were finite. The diagnostic stopped intentionally at the next batch boundary and produced the expected prefix verification receipt.

| First batch on rank 0 | Turbo calls | Native fallbacks | Turbo share by call count |
|---|---:|---:|---:|
| Triangle attention | 360 | 16 | 95.7% |
| Triangle multiplication | 360 | 16 | 95.7% |

Counts include recomputation. They do not measure the share of GPU time or identify the reason for each fallback. The subsequent [distributed study](profiling/scaling-20261224/README.md) covers each operator separately and together, with full timings and five-seed validation on Python 3.14.

## Interpreting the comparison

The suite adds three TurboPairFormer arms to native, OF3 Triton, cuEq and the working tree. The archived four-arm Python 3.12 measurements remain separate. Additional providers including DeepSpeed Evoformer, TriFast, Protenix, MegaFold and ScaleFold require separate integration and qualification. The staged four-target panel supports only a validation smoke check.

The [paper’s Table 13](https://arxiv.org/pdf/2610.05854#page=33) reports 5.55%, 8.45% and 9.63% reductions in step time against cuEq at 384, 640 and 768. Those runs used 100 steps and gradient accumulation of 16. Our 180-update timing window uses no accumulation. These numbers provide context only. The paper also reports extra memory for the deterministic attention backward pass, so report peak allocation at each crop alongside speed.

Before promoting a new path, run matched full continuations, calibrate numerical limits on captured training inputs and evaluate a larger frozen panel with independent training seeds.
