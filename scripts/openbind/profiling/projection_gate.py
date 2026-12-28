"""Forward-only, fixed-shape BF16 projection and gate probe on one H100.

Both weight arrays use linear's [out_features, in_features] layout. Each
accumulator stays FP32 over the entire reduction, then rounds once to BF16.
The SiLU and final multiplication have the same rounding boundaries as
gate_bf16. Agreement with a particular cuBLAS reduction needs a device check.
"""

import torch
import triton
import triton.language as tl

from openfold3.core.kernels.triton.dot_precision import tl_dot
from scripts.openbind.profiling.gate_bf16 import _device, _silu

ROWS = 768**2
# Tile M, N, K, warps, stages. Adjacent CTAs cover the same rows of X.
CONFIGS = {
    "m64n32k128": (64, 32, 128, 4, 1),
    "m64n64k128": (64, 64, 128, 4, 1),
    "m64n64k32": (64, 64, 32, 4, 3),
    "m128n64k64": (128, 64, 64, 8, 2),
}


@triton.jit
def _project(X, WA, WB, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    n = tl.program_id(0) * N + tl.arange(0, N)
    m = tl.program_id(1) * M + tl.arange(0, M)
    a = tl.full((M, N), 0.0, tl.float32)
    b = tl.full((M, N), 0.0, tl.float32)
    for start in range(0, 128, K):
        k = start + tl.arange(0, K)
        x = tl.load(X + m[:, None] * 128 + k[None, :])
        w = n[:, None] * 128 + k[None, :]
        wa = tl.load(WA + w)
        wb = tl.load(WB + w)
        a = tl_dot(x, tl.trans(wa), input_precision="ieee", acc=a)
        b = tl_dot(x, tl.trans(wb), input_precision="ieee", acc=b)
    av = a.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    bv = b.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    silu, _ = _silu(av)
    y = (silu * bv).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + m[:, None] * 512 + n[None, :], y)


def options(config):
    if type(config) is not str or config not in CONFIGS:
        raise ValueError("Unknown projection tile")
    m, n, k, warps, stages = CONFIGS[config]
    return dict(M=m, N=n, K=k), dict(
        num_warps=warps,
        num_stages=stages,
        enable_reflect_ftz=False,
        enable_fp_fusion=True,
    )


def _layout(x, wa, wb, out):
    shapes = ((ROWS, 128), (512, 128), (512, 128), (ROWS, 512))
    tensors = (x, wa, wb, out)
    if torch.is_grad_enabled() or not all(
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and t.dtype == torch.bfloat16
        and t.device == x.device
        and t.shape == shape
        and t.is_contiguous()
        and not t.is_neg()
        and not t.requires_grad
        and t.storage_offset() == 0
        for t, shape in zip(tensors, shapes, strict=True)
    ):
        raise ValueError("Expected dense forward-only BF16 projection buffers")
    _device(x)
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
    if any(lo % 16 for lo, _ in spans) or any(
        end > start for (_, end), (start, _) in zip(spans, spans[1:])
    ):
        raise ValueError("Expected independent 16-byte aligned buffers")


def launch(x, wa, wb, out, config):
    """Write out under torch.no_grad() and return the launched Triton kernel."""
    tile, launch_options = options(config)
    _layout(x, wa, wb, out)
    grid = (512 // tile["N"], ROWS // tile["M"])
    return _project[grid](x, wa, wb, out, **tile, **launch_options)
