"""BF16 pair normalization with the isolated pair_norm FP32 math."""

from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    X,
    W,
    Bias,
    Y,
    Mean,
    Rstd,
    N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    # Four rows on four warps keep the FP32 kernel's four adjacent values
    # per lane. Doubling the row tile for BF16 would change both reductions.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    if TRANSPOSE:
        source = (row % N) * N + row // N
    else:
        source = row
    x = tl.load(X + source[:, None] * 128 + col[None, :]).to(tl.float32)
    channel = tl.broadcast_to(col[None, :], ROWS, 128)
    weight = tl.load(W + channel)
    bias = tl.load(Bias + channel)
    mean = tl.sum(x, 1) * (1.0 / 128)
    centered = x - mean[:, None]
    variance = tl.sum(centered * centered, 1) * (1.0 / 128)
    rstd = tl.rsqrt(variance + EPS)
    normalized = centered * rstd[:, None]
    y = normalized * weight + bias
    # The BF16 output pointer rounds only once, after the full FP32 affine.
    tl.store(Y + row[:, None] * 128 + col[None, :], y)
    lane = tl.arange(0, 32)[None, :]
    stat = row[:, None] + lane
    tl.store(Mean + stat, mean[:, None], mask=lane == 0)
    tl.store(Rstd + stat, rstd[:, None], mask=lane == 0)


def _validate(x, weight, bias, eps):
    if (
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[1] != x.shape[2]
        or x.shape[1] not in (384, 640, 768)
        or x.shape[-1] != 128
        or x.dtype != torch.bfloat16
        or x.layout != torch.strided
        or not (x.is_contiguous() or x.transpose(-2, -3).is_contiguous())
        or eps != 1e-5
        or any(
            t.device != x.device
            or t.dtype != torch.float32
            or t.layout != torch.strided
            or t.shape != (128,)
            or not t.is_contiguous()
            for t in (weight, bias)
        )
    ):
        raise ValueError("Expected square BF16 pairs and FP32 affine parameters")


class _PairNormBF16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        n = x.shape[1]
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        mean = x.new_empty((1, n, n, 1), dtype=torch.float32)
        rstd = torch.empty_like(mean)
        _forward[(n * n // 4,)](
            x,
            weight,
            bias,
            y,
            mean,
            rstd,
            n,
            not x.is_contiguous(),
            4,
            eps,
            num_warps=4,
        )
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        # Native layer norm uses contiguous inputs. Combine the upcast and
        # layout change when the saved pair or incoming gradient is transposed.
        dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
            dy.float(memory_format=torch.contiguous_format),
            x.float(memory_format=torch.contiguous_format),
            [128],
            mean,
            rstd,
            weight,
            bias,
            ctx.needs_input_grad[:3],
        )
        return dx.bfloat16() if dx is not None else None, dw, db, None


@cache
def _h100(device):
    return torch.cuda.get_device_capability(device) == (9, 0) and (
        "H100" in torch.cuda.get_device_name(device)
    )


def pair_norm_bf16(x, weight, bias, eps):
    """Fuse BF16 input and output conversions into the FP32 forward."""
    _validate(x, weight, bias, eps)
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or not _h100(x.device)
    ):
        raise ValueError("Pair normalization requires the current H100")
    return _PairNormBF16.apply(x, weight, bias, eps)
