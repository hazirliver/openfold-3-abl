# TurboPairFormer on Hopper · static instruction audit

The local sm_90a build contains **289 device functions** in 5 extensions. The table counts functions containing at least one instruction in each column. Columns can overlap.

| Extension | Functions | HGMMA | HMMA | UTMALDG | LDGSTS | QGMMA |
|---|---:|---:|---:|---:|---:|---:|
| delta | 2 | 0 | 0 | 0 | 0 | 0 |
| dkdv | 113 | 48 | 112 | 48 | 64 | 0 |
| dq_dbias | 79 | 28 | 76 | 0 | 12 | 0 |
| forward | 84 | 48 | 80 | 48 | 32 | 0 |
| trimul | 11 | 0 | 3 | 0 | 2 | 0 |

HGMMA denotes warpgroup matrix operations, HMMA warp-level matrix operations, UTMALDG tensor memory loads, LDGSTS global-to-shared copies and QGMMA FP8 warpgroup matrix operations. See [NVIDIA's instruction reference](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html).

## Compiled width 32

The [OF3 PairFormer](../../../openfold3/projects/of3_all_atom/config/model_config.py#L293-L306) uses four heads of width 32. The table selects known attention families with a first integer template argument of 32. Each range gives the minimum and maximum across specializations. Registers are per thread. Instruction counts refer to static sites in one function. Loops, branches and differing matrix tile sizes prevent converting these counts to executed operations or utilization.

| Family | Variants | Registers | HGMMA | HMMA | UTMALDG | LDGSTS | QGMMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forward with TMA | 16 | 86–97 | 2 | 16 | 4–6 | 0 | 0 |
| Forward fallback | 8 | 80–96 | 0 | 32 | 0 | 24 | 0 |
| Single-reconstruction backward | 4 | 128 | 8 | 48 | 0 | 40 | 0 |
| Split dQ/dBias | 12 | 126–134 | 0 | 48 | 0 | 0 | 0 |
| Split dQ/dBias warpgroup | 4 | 128 | 8 | 16 | 0 | 0 | 0 |
| Split dK/dV | 16 | 96–128 | 0–4 | 16–32 | 0–6 | 0–24 | 0 |
| Split dK/dV with extra delta | 16 | 96–136 | 0–4 | 16–32 | 0–6 | 0–24 | 0 |

## Expected dispatch in 0.1.3.post1

**The main width-32 attention path already contains warpgroup matrix operations in both directions.** The most useful next measurement is the single-reconstruction backward pass, which uses LDGSTS staging. Check whether staging or gradient reduction limits the step before investing in TMA changes.

- In the wheel's `turbopairformer_triangle_forward.cu` (1492–1505, 1823–1856), supported BF16 inputs with width 32 and a valid plane count enter the TMA variant. At local batch one, four heads and 384–768 outer positions, the plane count fits. Bias alignment determines whether the bias also uses TMA.
- In `_triangle_attention.py` (316–343) the public autograd path computes delta and requests single-reconstruction backward. See `turbopairformer_triangle_dq_dbias.cu` (1196–1284, 2415–2436). Some separate split dK/dV variants contain TMA loads. Their presence cannot establish TMA execution in public backward.
- In `_trimul.py` (247–249, 342–362) multiplication also calls PyTorch matrix operations. Their library kernels are outside these five extensions. The scan also excludes the OF3 projections surrounding [the attention adapter](../../../scripts/openbind/turbo.py#L37-L45).

The [first-batch dispatch counts](../turbopairformer.md) measure calls to the provider and fallbacks. To verify the executed variants, compare wheel hashes with the training runtime, trace the provider on matched 384 and 640 inputs and identify the actual kernel symbols. Collect executed instruction counts, warp stalls, register usage, L2 traffic and elapsed time on those shapes. No live GPU evidence is inferred from this scan.

## Reproduction

Run `python3 -B scripts/openbind/profiling/tpf_sass.py` in an environment with the wheel and NVIDIA cuobjdump. Alternatively pass `--package "$TPF_PACKAGE" --cuobjdump "$CUOBJDUMP"`, where the package directory contains `_build_manifest.json` and `_ext`. Use `--json` for per-function symbol hashes, register counts and static instruction counts.

The scanner checks the wheel's packaged source and extension hashes against its own manifest, then reconciles the disassembly with the resource records. The manifest SHA-256 was `0eaa39cd5e5b5131d09e391842f9e2d94f280cec1db2650987101fe5204e0921`. The disassembler was cuobjdump V12.8.55.
