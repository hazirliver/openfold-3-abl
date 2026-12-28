"""Isolated H100 SiLU(a) * b with the stock BF16 rounding boundaries.

The pilot accepts only dense BF16 inputs and upstream gradients. A separate
vector entry point runs the same arithmetic on diagnostic bit patterns.
The two projections are read-only, including during backward.
"""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_BLOCK = 1024
_OPTIONS = dict(num_warps=4, enable_reflect_ftz=False, enable_fp_fusion=True)


@triton.jit
def _silu(a):
    # ATen's SM90 BF16 SiLU uses FP32 expf and a rounded division. Multiplying
    # a by the rounded reciprocal instead can change the BF16 result.
    den = 1.0 + libdevice.exp(-a)
    value = tl.div_rn(a, den).to(tl.bfloat16, fp_downcast_rounding="rtne")
    return value.to(tl.float32), den


@triton.jit
def _forward(A, B, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, mask=i < N, other=0.0).to(tl.float32)
    b = tl.load(B + i, mask=i < N, other=0.0).to(tl.float32)
    silu, _ = _silu(a)
    y = (silu * b).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + i, y, mask=i < N)


@triton.jit
def _backward(A, B, DY, DA, DB, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, mask=i < N, other=0.0).to(tl.float32)
    b = tl.load(B + i, mask=i < N, other=0.0).to(tl.float32)
    dy = tl.load(DY + i, mask=i < N, other=0.0).to(tl.float32)
    silu, den = _silu(a)
    # The upstream gradient of SiLU is first stored as BF16 by MulBackward.
    ds = (dy * b).to(tl.bfloat16, fp_downcast_rounding="rtne")
    one = tl.full((BLOCK,), 1.0, tl.float32)
    s = tl.div_rn(one, den)
    # Match the two FMULs and contracted inner addition in ATen SiLU backward.
    da = (ds.to(tl.float32) * s) * tl.fma(a, one - s, one)
    db = dy * silu
    tl.store(DA + i, da.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=i < N)
    tl.store(DB + i, db.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=i < N)


def _dense(a, b):
    if (
        not all(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and not t.is_neg()
            for t in (a, b)
        )
        or a.shape != b.shape
        or a.device != b.device
    ):
        raise ValueError("Expected matching contiguous BF16 tensors")


@cache
def _hopper(device):
    return torch.cuda.get_device_capability(device) == (9, 0) and (
        "H100" in torch.cuda.get_device_name(device)
    )


def _device(a):
    if (
        not a.is_cuda
        or a.device.index != torch.cuda.current_device()
        or not _hopper(a.device)
    ):
        raise ValueError("Expected tensors on the current H100")


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        y = torch.empty_like(a)
        n = a.numel()
        _forward[(triton.cdiv(n, _BLOCK),)](a, b, y, n, _BLOCK, **_OPTIONS)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        _dense(a, dy)
        _device(a)
        da, db = torch.empty_like(a), torch.empty_like(b)
        n = a.numel()
        _backward[(triton.cdiv(n, _BLOCK),)](a, b, dy, da, db, n, _BLOCK, **_OPTIONS)
        return da, db


def gate_bf16(a, b):
    """Run the dense [768, 768, 512] probe with optional leading singleton."""
    _dense(a, b)
    if a.shape not in ((768, 768, 512), (1, 768, 768, 512)):
        raise ValueError("Expected 768 x 768 x 512 projections")
    _device(a)
    return _Gate.apply(a, b)


def gate_bf16_vector(a, b):
    """Exercise the same kernels on a nonempty vector with 32-bit indexing."""
    _dense(a, b)
    if a.ndim != 1 or not 0 < a.numel() < 2**31:
        raise ValueError("Expected nonempty BF16 diagnostic vectors")
    _device(a)
    return _Gate.apply(a, b)
