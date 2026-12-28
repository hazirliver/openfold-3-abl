"""Isolated SM90 projection to contiguous [batch, plane, head, row, channel].

Three independent BF16 linears share a dense BF16 input. Each weight is an
FP32 leaf with its own BF16 cast and gradient. The reference uses the installed
TPF gather. The candidate changes only the forward GEMMs and their stores.
Exact agreement with cuBLAS, including the shared input gradient, must be
tested on the device. Only dense first-order output gradients are supported.
"""

import torch
import triton
import triton.language as tl

from openfold3.core.kernels.triton.dot_precision import tl_dot
from scripts.openbind.profiling.gate_bf16 import _device

SIZE = 768
# Tile rows, columns, reduction, warps and stages. Rows never cross planes.
CONFIGS = {
    "m64n64k128": (64, 64, 128, 4, 1),
    "m64n128k128": (64, 128, 128, 4, 1),
    "m128n128k64": (128, 128, 64, 8, 2),
}


@triton.jit
def _project(
    X, W, Y, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr
):
    plane = tl.program_id(2) * S * 128
    row = tl.program_id(1) * M + tl.arange(0, M)
    col = tl.program_id(0) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0.0, tl.float32)
    for start in range(0, 128, K):
        k = start + tl.arange(0, K)
        x = tl.load(X + plane + row[:, None] * 128 + k[None, :])
        w = tl.load(W + col[:, None] * 128 + k[None, :])
        acc = tl_dot(x, tl.trans(w), input_precision="ieee", acc=acc)
    head_channel = (col // 32) * S * 32 + col % 32
    out = acc.to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + plane + row[:, None] * 32 + head_channel[None, :], out)


def options(config):
    if type(config) is not str or config not in CONFIGS:
        raise ValueError("Unknown head projection tile")
    m, n, k, warps, stages = CONFIGS[config]
    return dict(S=SIZE, M=m, N=n, K=k), dict(
        num_warps=warps,
        num_stages=stages,
        enable_reflect_ftz=False,
        enable_fp_fusion=True,
    )


def _dense(t, x, shape, dtype):
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and t.device == x.device
        and t.shape == shape
        and t.dtype == dtype
        and t.is_contiguous()
        and not t.is_neg()
        and t.storage_offset() == 0
    )


def _layout(x, weights, dtype, out=None):
    if (
        not _dense(x, x, (1, SIZE, SIZE, 128), torch.bfloat16)
        or not all(_dense(w, x, (128, 128), dtype) for w in weights)
        or (
            out is not None
            and not _dense(out, x, (1, SIZE, 4, SIZE, 32), torch.bfloat16)
        )
    ):
        raise ValueError("Invalid dense projection layout or dtype")
    _device(x)
    buffers = (x, *weights) if out is None else (x, *weights, out)
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in buffers)
    if any(lo % 16 for lo, _ in spans) or any(
        end > start for (_, end), (start, _) in zip(spans, spans[1:])
    ):
        raise ValueError("Expected independent 16-byte aligned buffers")


def _launch(x, w, out, config):
    tile, flags = options(config)
    grid = (128 // tile["N"], SIZE // tile["M"], SIZE)
    return _project[grid](x, w, out, **tile, **flags)


def launch(x, w, out, config):
    """One no-grad projection with pre-cast BF16 weight and preallocated output.

    Returns the launched Triton kernel for inspecting machine code and resources.
    """
    if (
        torch.is_grad_enabled()
        or not isinstance(out, torch.Tensor)
        or out.requires_grad
    ):
        raise ValueError("Expected a no-grad launch with a detached output")
    _layout(x, (w,), torch.bfloat16, out)
    return _launch(x, w, out, config)


def reference(x, wq, wk, wv):
    """Use three bias-free native linears and the wheel's one fused gather."""
    from turbopairformer._triangle_attention import _PackQKV

    weights = (wq, wk, wv)
    _layout(x, weights, torch.float32)
    with torch.amp.autocast(x.device.type, enabled=False):
        projected = [
            torch.nn.functional.linear(x, w.bfloat16())
            .view(1, SIZE, SIZE, 4, 32)
            .transpose(-2, -3)
            for w in weights
        ]
        packed = _PackQKV.apply(*projected, SIZE, 4, SIZE, 32)
        return tuple(t.view(1, SIZE, 4, SIZE, 32) for t in packed)


class _Head(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, config):
        out = x.new_empty((1, SIZE, 4, SIZE, 32))
        _launch(x, w, out, config)
        ctx.save_for_backward(w, x)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        w, x = ctx.saved_tensors
        if not _dense(dy, x, (1, SIZE, 4, SIZE, 32), torch.bfloat16):
            raise ValueError("Expected a dense BF16 upstream gradient")
        # The stock gather passes dy through. The transpose/view backward
        # materializes row-major dy once for both native mm calls. Keep each
        # gradient contribution separate so autograd owns BF16 accumulation.
        with torch.amp.autocast(x.device.type, enabled=False):
            rows = dy.transpose(-2, -3).reshape(-1, 128)
            dw = rows.t().mm(x.view(-1, 128)) if ctx.needs_input_grad[1] else None
            dx = rows.mm(w).view_as(x) if ctx.needs_input_grad[0] else None
        return dx, dw, None


def project(x, wq, wk, wv, config):
    """Run three independent direct-store linears with native mm backwards."""
    weights = (wq, wk, wv)
    _layout(x, weights, torch.float32)
    with torch.amp.autocast(x.device.type, enabled=False):
        return tuple(_Head.apply(x, w.bfloat16(), config) for w in weights)
