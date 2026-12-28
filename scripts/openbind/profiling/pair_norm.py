"""Isolated 128-channel FP32 normalization replay. No model registration."""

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
    # One 128-thread block processes four 128-channel rows. Each row is
    # contiguous, including when the outer pair dimensions are interchanged.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    if TRANSPOSE:
        source = (row % N) * N + row // N
    else:
        source = row
    x = tl.load(X + source[:, None] * 128 + col[None, :])
    # Preserve the row layout through the affine loads and statistic stores.
    # Separate one-dimensional tensors require cross-warp layout conversions.
    channel = tl.broadcast_to(col[None, :], ROWS, 128)
    weight = tl.load(W + channel)
    bias = tl.load(Bias + channel)
    mean = tl.sum(x, 1) * (1.0 / 128)
    centered = x - mean[:, None]
    variance = tl.sum(centered * centered, 1) * (1.0 / 128)
    rstd = tl.rsqrt(variance + EPS)
    normalized = centered * rstd[:, None]
    y = normalized * weight + bias
    tl.store(Y + row[:, None] * 128 + col[None, :], y)
    # The reduction leaves one scalar per warp. Only its first lane writes.
    lane = tl.arange(0, 32)[None, :]
    stat = row[:, None] + lane
    tl.store(Mean + stat, mean[:, None], mask=lane == 0)
    tl.store(Rstd + stat, rstd[:, None], mask=lane == 0)


def _validate(x, weight, bias, eps):
    if (
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[1] != x.shape[2]
        or x.shape[-1] != 128
        or x.shape[1] not in (384, 640, 768)
        or eps != 1e-5
        or any(
            t.device != x.device
            or t.dtype != torch.float32
            or t.layout != torch.strided
            for t in (x, weight, bias)
        )
        or any(t.shape != (128,) or not t.is_contiguous() for t in (weight, bias))
        or not (x.is_contiguous() or x.transpose(-2, -3).is_contiguous())
    ):
        raise ValueError("Expected a captured square FP32 pair normalization")


class _PairNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        n = x.shape[1]
        if n * n % 4:
            raise ValueError("Incomplete row tile")
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        mean = x.new_empty((1, n, n, 1))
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
        dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
            dy, x, [128], mean, rstd, weight, bias, ctx.needs_input_grad[:3]
        )
        return dx, dw, db, None


def pair_norm(x, weight, bias, eps):
    """Replay the forward in FP32. The reductions can round differently."""
    _validate(x, weight, bias, eps)
    if not x.is_cuda:
        raise ValueError("Pair normalization replay requires CUDA")
    return _PairNorm.apply(x, weight, bias, eps)
