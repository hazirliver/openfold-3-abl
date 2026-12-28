"""BF16-only SwiGLU with both gradients produced in one kernel.

The backward recomputes SiLU. Round the two intermediate products to
BF16 at eager's materialization points. The caller enforces exact shapes.
"""

import torch
import triton
import triton.language as tl
from gate_kernel import gate


@triton.jit
def gradients(a, b, upstream, da, db, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + i).to(tl.float32)
    y = tl.load(b + i).to(tl.float32)
    g = tl.load(upstream + i).to(tl.float32)
    s = tl.sigmoid(x)
    ds = (g * y).to(tl.bfloat16).to(tl.float32)
    u = (x * s).to(tl.bfloat16).to(tl.float32)
    tl.store(da + i, (ds * s) * (1.0 + x * (1.0 - s)))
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
        gate[(a.numel() // BLOCK,)](a, b, result, None, None, False, BLOCK)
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
        gradients[(a.numel() // BLOCK,)](a, b, upstream, da, db, BLOCK)
        return da, db
