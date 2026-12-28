"""Isolated BF16 shared-mask multiply and residual add for an H100 probe."""

from functools import cache
from importlib.util import find_spec

import torch

if find_spec("triton") is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _residual(
        X, Update, Mask, Y, N: tl.constexpr, SWAPPED: tl.constexpr, ROWS: tl.constexpr
    ):
        tl.static_assert(N * N % ROWS == 0)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, 128)
        # Traverse the dense update. Residual and output share their strides.
        xrow = (row % N) * N + row // N if SWAPPED else row
        xi = xrow[:, None] * 128 + col[None, :]
        ui = row[:, None] * 128 + col[None, :]
        mi = (row % N)[:, None] * 128 + col[None, :]
        x = tl.load(X + xi).to(tl.float32)
        u = tl.load(Update + ui).to(tl.float32)
        m = tl.load(Mask + mi).to(tl.float32)
        # Match the intermediate written by torch.mul before torch.add.
        product = (u * m).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(Y + xi, x + product.to(tl.float32))


@cache
def _hopper(device):
    return torch.cuda.get_device_capability(device) == (9, 0) and (
        "H100" in torch.cuda.get_device_name(device)
    )


class _Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, update, mask):
        ctx.save_for_backward(mask)
        if x.device.type == "cpu":
            # CPU rehearsal of the rounding boundaries and custom backward.
            product = (update.float() * mask.float()).bfloat16()
            return (x.float() + product.float()).bfloat16()
        n = x.size(1)
        y = torch.empty_like(x)
        _residual[(n * n // 8,)](
            x,
            update,
            mask,
            y,
            n,
            not x.is_contiguous(),
            8,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return y

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors
        return grad, grad * mask, None


def residual_bf16(x, update, mask):
    """Add an independently rounded update with a fixed row-shared mask."""
    if (
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[1] != x.shape[2]
        or x.shape[-1] != 128
        or update.shape != x.shape
        or mask.shape != (1, 1, x.shape[2], 128)
        or mask.requires_grad
        or not (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
        or not update.is_contiguous()
        or not mask.is_contiguous()
        or any(
            v.device != x.device
            or v.dtype != torch.bfloat16
            or v.layout != torch.strided
            for v in (x, update, mask)
        )
    ):
        raise ValueError(
            "Expected square BF16 residual, dense update and fixed row mask"
        )
    if x.device.type != "cpu" and (
        not x.is_cuda
        or x.size(1) != 768
        or x.device.index != torch.cuda.current_device()
        or not _hopper(x.device)
    ):
        raise ValueError("Expected 768 tokens on the current H100")
    return _Residual.apply(x, update, mask)
