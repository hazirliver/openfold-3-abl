"""Isolated BF16 pair normalization with a deterministic FP32 backward."""

import torch
import triton
import triton.language as tl

from scripts.openbind.profiling.pair_norm_bf16 import _h100, _PairNormBF16, _validate

# All three crops divide evenly into 2,048 groups of four-row tiles. The
# per-group weight and bias sums occupy 2 MiB regardless of sequence length.
_GROUPS = 2048
_ROWS = 4
_COLS = 8


@triton.jit
def _lane_quads(values, rows: tl.constexpr):
    # Leave exactly four consecutive channels with each lane. Splitting
    # the last dimension twice separates even and odd channels first.
    even, odd = tl.split(tl.reshape(values, (rows, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _backward(
    X,
    DY,
    W,
    Mean,
    Rstd,
    DX,
    Partial,
    N: tl.constexpr,
    SWAP_X: tl.constexpr,
    SWAP_DY: tl.constexpr,
    GROUPS: tl.constexpr,
    ROWS: tl.constexpr,
):
    tl.static_assert(N * N % (GROUPS * ROWS) == 0)
    group = tl.program_id(0)
    first = group * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    channel = tl.broadcast_to(col[None, :], ROWS, 128)
    weight = tl.load(W + channel)
    dw = tl.full((ROWS, 128), 0.0, tl.float32)
    db = tl.full((ROWS, 128), 0.0, tl.float32)
    # One warp owns a full row. Adjacent groups walk adjacent tiles in
    # logical output order, even when just one of X and DY is transposed.
    for offset in range(0, N * N, GROUPS * ROWS):
        row = first + offset
        if SWAP_X or SWAP_DY:
            swapped = (row % N) * N + row // N
        x_row = swapped if SWAP_X else row
        dy_row = swapped if SWAP_DY else row
        x = tl.load(X + x_row[:, None] * 128 + col[None, :]).to(tl.float32)
        dy = tl.load(DY + dy_row[:, None] * 128 + col[None, :]).to(tl.float32)
        mean = tl.load(Mean + row)[:, None]
        rstd = tl.load(Rstd + row)[:, None]
        normalized = (x - mean) * rstd
        dw = tl.fma(dy, normalized, dw)
        db += dy
        weighted = dy * weight
        # Match the 128-channel vectorized CUDA FP32 input gradient in
        # torch 2.10. Each lane sums its four products in channel order
        # before the warp reduction. Different groupings can round a
        # sparse high-magnitude component to an adjacent BF16 value.
        a, b, c, d = _lane_quads(weighted, ROWS)
        sum_dy = tl.sum(((a + b) + c) + d, 1)
        p, q, r, s = _lane_quads(weighted * (x - mean), ROWS)
        scale = tl.broadcast_to(rstd, ROWS, 32)
        inner = tl.fma(q, scale, p * scale)
        inner = tl.fma(r, scale, inner)
        sum_dyx = tl.sum(tl.fma(s, scale, inner), 1)
        adjusted = tl.fma(128.0 * weight, dy, -normalized * sum_dyx[:, None])
        dx = (adjusted - sum_dy[:, None]) * (rstd * (1.0 / 128))
        tl.store(DX + row[:, None] * 128 + col[None, :], dx)

    # Each group owns a unique slot. Only these sums cross warp boundaries.
    tl.store(Partial + group * 256 + col, tl.sum(dw, 0))
    tl.store(Partial + group * 256 + 128 + col, tl.sum(db, 0))


@triton.jit
def _affine(Partial, DW, DB, GROUPS: tl.constexpr, COLS: tl.constexpr):
    # One fixed reduction per channel. Read 32-byte sectors of adjacent
    # channels from each group and write the two FP32 gradients separately.
    start = tl.program_id(0) * COLS
    col = start + tl.arange(0, COLS)
    row = tl.arange(0, GROUPS)
    values = tl.load(Partial + row[:, None] * 256 + col[None, :])
    total = tl.sum(values, 0)
    if start < 128:
        tl.store(DW + col, total)
    else:
        tl.store(DB + (col - 128), total)


def _validate_grad(x, dy):
    if (
        dy.dtype != torch.bfloat16
        or dy.shape != x.shape
        or dy.device != x.device
        or dy.layout != torch.strided
        or not (dy.is_contiguous() or dy.transpose(-2, -3).is_contiguous())
    ):
        raise ValueError("Expected dense or token-transposed BF16 pair gradient")


class _PairNormGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        return _PairNormBF16.forward(ctx, x, weight, bias, eps)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        _validate_grad(x, dy)
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        dw, db = torch.empty_like(weight), torch.empty_like(bias)
        partial = weight.new_empty((_GROUPS, 2, 128))
        _backward[(_GROUPS,)](
            x,
            dy,
            weight,
            mean,
            rstd,
            dx,
            partial,
            x.shape[1],
            not x.is_contiguous(),
            not dy.is_contiguous(),
            _GROUPS,
            _ROWS,
            num_warps=4,
        # Round the four weighted products before adding. Only the
        # explicitly named fma calls should contract.
        enable_fp_fusion=False,
        )
        _affine[(256 // _COLS,)](partial, dw, db, _GROUPS, _COLS, num_warps=8)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            db if ctx.needs_input_grad[2] else None,
            None,
        )


def pair_norm_grad(x, weight, bias, eps):
    """Run the same BF16 forward and a two-kernel backward on the current H100."""
    _validate(x, weight, bias, eps)
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or not _h100(x.device)
    ):
        raise ValueError("Pair normalization requires the current H100")
    return _PairNormGrad.apply(x, weight, bias, eps)
