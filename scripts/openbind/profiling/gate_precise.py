"""One-round division and full-precision exponentials in the BF16 gate.

Follow the rounding points of the ATen CUDA SiLU path for both passes.
The branch is specialized at compile time. Preserve BF16 intermediate
rounding on the gate and upstream multiplications.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def operation(a, b, out, upstream, da, db, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + i).to(tl.float32)
    y = tl.load(b + i).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-x)
    u = tl.div_rn(x, denominator).to(tl.bfloat16).to(tl.float32)
    if upstream is None:
        tl.store(out + i, u * y)
    else:
        g = tl.load(upstream + i).to(tl.float32)
        ds = (g * y).to(tl.bfloat16).to(tl.float32)
        ones = tl.full((BLOCK,), 1.0, tl.float32)
        s = tl.div_rn(ones, denominator)
        tl.store(da + i, (ds * s) * tl.fma(x, 1.0 - s, ones))
        tl.store(db + i, g * u)


BLOCK = 1024


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        if not (
            a.is_cuda
            and a.device == b.device
            and a.dtype == b.dtype == torch.bfloat16
            and a.shape == b.shape
            and a.is_contiguous()
            and b.is_contiguous()
            and 0 < a.numel() < 2**31
            and a.numel() % BLOCK == 0
        ):
            raise ValueError("Unexpected BF16 activation")
        result = torch.empty_like(a)
        operation[(a.numel() // BLOCK,)](a, b, result, None, None, None, BLOCK)
        ctx.save_for_backward(a, b)
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        a, b = ctx.saved_tensors
        if not (
            upstream.dtype == a.dtype
            and upstream.shape == a.shape
            and upstream.device == a.device
            and upstream.is_contiguous()
        ):
            raise ValueError("Unexpected gate gradient")
        da, db = torch.empty_like(a), torch.empty_like(b)
        operation[(a.numel() // BLOCK,)](a, b, None, upstream, da, db, BLOCK)
        return da, db
