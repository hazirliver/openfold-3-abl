"""Isolated SM90 BF16 output gate, with native first-order derivatives.

The dense linear uses BF16 operands, an FP32 accumulator and a BF16 result.
Sigmoid rounds to BF16 before multiplication. A gradient-enabled call also
writes the rounded sigmoid for the native sigmoid backward kernel. No-grad
calls need only the product. Exact cuBLAS and sigmoid parity require a device
check on the target stack.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from openfold3.core.kernels.triton.dot_precision import tl_dot
from scripts.openbind.profiling.gate_bf16 import _dense, _device

SIZE = 768
CONFIGS = {
    # Tile M, N, K, warps, stages.
    "m64n64k128": (64, 64, 128, 4, 1),
    "m64n128k128": (64, 128, 128, 4, 1),
}
_BLOCK = 1024
_FLAGS = dict(enable_reflect_ftz=False, enable_fp_fusion=True)


@triton.jit
def _epilogue(a, o, Y, G, i, valid, SAVE: tl.constexpr):
    one = tl.full(a.shape, 1.0, tl.float32)
    denominator = one + libdevice.exp(-a.to(tl.float32))
    value = tl.div_rn(one, denominator)
    g = value.to(tl.bfloat16, fp_downcast_rounding="rtne")
    y = (o.to(tl.float32) * g.to(tl.float32)).to(
        tl.bfloat16, fp_downcast_rounding="rtne"
    )
    if SAVE and valid is None:
        # Keep a single sigmoid for the two projection stores. Triton 3.6
        # otherwise rematerializes it in two layouts. Keep N innermost so
        # both buffers receive vectorized stores.
        vals = tl.permute(tl.join(g, y), 0, 2, 1)
        buffers = tl.where(tl.arange(0, 2) == 0, G, Y)
        tl.store(buffers[None, :, None] + i[:, None, :], vals)
    else:
        if SAVE:
            tl.store(G + i, g, mask=valid)
        tl.store(Y + i, y, mask=valid)


@triton.jit
def _point(A, O, Y, G, SIZE: tl.constexpr, BLOCK: tl.constexpr, SAVE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    a = tl.load(A + i, mask=valid, other=0.0)
    o = tl.load(O + i, mask=valid, other=0.0)
    _epilogue(a, o, Y, G, i, valid, SAVE)


@triton.jit
def _project(
    X, O, W, Y, G, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SAVE: tl.constexpr
):
    m = tl.program_id(1) * M + tl.arange(0, M)
    n = tl.program_id(0) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    x = tl.load(X + m[:, None] * 128 + k[None, :])
    w = tl.load(W + n[:, None] * 128 + k[None, :])
    projection = tl_dot(x, tl.trans(w), input_precision="ieee")
    a = projection.to(tl.bfloat16, fp_downcast_rounding="rtne")
    i = m[:, None] * 128 + n[None, :]
    o = tl.load(O + i)
    _epilogue(a, o, Y, G, i, None, SAVE)


def options(config):
    if type(config) is not str or config not in CONFIGS:
        raise ValueError("Unknown output gate tile")
    m, n, k, warps, stages = CONFIGS[config]
    return dict(M=m, N=n, K=k), dict(num_warps=warps, num_stages=stages, **_FLAGS)


def metadata(kernel):
    """Return numeric metadata for a launched projection kernel."""
    return dict(
        registers=kernel.n_regs,
        spills=kernel.n_spills,
        shared_bytes=kernel.metadata.shared,
        ptx_wgmma=kernel.asm["ptx"].count("wgmma.mma_async.sync.aligned."),
    )


def _independent(*tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
    if any(lo % 16 for lo, _ in spans) or any(
        end > start for (_, end), (start, _) in zip(spans, spans[1:])
    ):
        raise ValueError("Expected independent 16-byte aligned buffers")


def _layout(x, o, w, dtype=torch.float32, outputs=()):
    _dense(x, o)
    if (
        x.shape != (1, SIZE, SIZE, 128)
        or not isinstance(w, torch.Tensor)
        or w.shape != (128, 128)
        or w.layout != torch.strided
        or w.device != x.device
        or w.dtype != dtype
        or w.is_neg()
        or not w.is_contiguous()
        or any(t.storage_offset() != 0 for t in (x, o, w))
    ):
        raise ValueError("Unexpected output gate layout or dtype")
    for t in outputs:
        _dense(x, t)
        if t.requires_grad or t.storage_offset() != 0:
            raise ValueError("Expected detached, zero-offset outputs")
    _device(x)
    _independent(x, o, w, *outputs)


def _launch(x, o, w, out, config, gate):
    tile, flags = options(config)
    grid = (128 // tile["N"], SIZE**2 // tile["M"])
    return _project[grid](
        x,
        o,
        w,
        out,
        out if gate is None else gate,
        **tile,
        SAVE=gate is not None,
        **flags,
    )


def launch(x, o, w_bf16, out, config, *, gate=None):
    """Inspect either specialization using preallocated outputs under no_grad."""
    if torch.is_grad_enabled():
        raise ValueError("Expected no-grad launch")
    outputs = (out,) if gate is None else (out, gate)
    _layout(x, o, w_bf16, torch.bfloat16, outputs)
    return _launch(x, o, w_bf16, out, config, gate)


def _launch_point(a, o, out, gate):
    size = a.numel()
    return _point[(triton.cdiv(size, _BLOCK),)](
        a,
        o,
        out,
        out if gate is None else gate,
        size,
        _BLOCK,
        gate is not None,
        num_warps=4,
        **_FLAGS,
    )


def _vjp(dy, o, gate):
    _dense(dy, o)
    _device(dy)
    # Keep MulBackward's BF16 gradient boundary before native SigmoidBackward.
    return torch.ops.aten.sigmoid_backward.default(dy * o, gate), dy * gate


class _Point(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, o, save):
        out = torch.empty_like(a)
        gate = torch.empty_like(a) if save else None
        _launch_point(a, o, out, gate)
        if save:
            ctx.save_for_backward(o, gate)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        with torch.autocast(dy.device.type, enabled=False):
            da, do = _vjp(dy, *ctx.saved_tensors)
        return da, do, None


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, o, w, config, save):
        out = torch.empty_like(x)
        gate = torch.empty_like(x) if save else None
        _launch(x, o, w, out, config, gate)
        if save:
            ctx.save_for_backward(x, o, w, gate)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, o, w, gate = ctx.saved_tensors
        with torch.autocast(dy.device.type, enabled=False):
            da, do = _vjp(dy, o, gate)
            rows = da.view(-1, 128)
            dw = rows.t().mm(x.view(-1, 128)) if ctx.needs_input_grad[2] else None
            dx = rows.mm(w).view_as(x) if ctx.needs_input_grad[0] else None
        return dx, do, dw, None, None


def _save(*inputs):
    return torch.is_grad_enabled() and any(t.requires_grad for t in inputs)


def reference(x, o, w):
    """Native BF16 linear, sigmoid and multiply, with an FP32 weight leaf."""
    _layout(x, o, w)
    with torch.autocast(x.device.type, enabled=False):
        a = torch.nn.functional.linear(x, w.bfloat16())
        return o * torch.sigmoid(a)


def pointwise(x, o, w):
    """Fuse just sigmoid and multiplication after native BF16 linear."""
    _layout(x, o, w)
    with torch.autocast(x.device.type, enabled=False):
        a = torch.nn.functional.linear(x, w.bfloat16())
        return _Point.apply(a, o, _save(a, o))


def project(x, o, w, config="m64n128k128"):
    """Fuse the projection and gate with explicit BF16 rounding boundaries."""
    _layout(x, o, w)
    with torch.autocast(x.device.type, enabled=False):
        return _Project.apply(x, o, w.bfloat16(), config, _save(x, o, w))


def vector(a, o):
    """Diagnostic preactivations. Set o to ones to recover the rounded sigmoid."""
    _dense(a, o)
    if a.ndim != 1 or not 0 < a.numel() < 2**31:
        raise ValueError("Expected nonempty diagnostic vectors")
    _device(a)
    _independent(a, o)
    return _Point.apply(a, o, _save(a, o))
