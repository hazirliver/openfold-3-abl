"""First-order BF16 derivative of the isolated SM90 output gate.

The dense ATen CUDA 2.10 sigmoid_backward kernel rounds the complement
and the first product separately. Its multiplication order matters even for
finite BF16 operands. The saved gate is the rounded sigmoid, not its input.
"""

import torch
import triton
import triton.language as tl

from scripts.openbind.profiling.gate_bf16 import _dense, _device

_BLOCK = 1024
_FLAGS = dict(num_warps=4, enable_reflect_ftz=False, enable_fp_fusion=False)


@triton.jit
def _backward(DY, O, G, DA, DO, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    dy = tl.load(DY + i, mask=valid, other=0.0).to(tl.float32)
    o = tl.load(O + i, mask=valid, other=0.0).to(tl.float32)
    g = tl.load(G + i, mask=valid, other=0.0).to(tl.float32)
    # MulBackward produces a BF16 gradient for the sigmoid branch.
    dg = (dy * o).to(tl.bfloat16, fp_downcast_rounding="rtne")
    # ATen SM90 sigmoid_backward_kernel_cuda uses FADD, F2F.BF16,
    # FMUL, F2F.BF16, FMUL, then BF16 packing for each lane.
    complement = (1.0 - g).to(tl.bfloat16, fp_downcast_rounding="rtne")
    inner = (dg.to(tl.float32) * complement.to(tl.float32)).to(
        tl.bfloat16, fp_downcast_rounding="rtne"
    )
    da = (inner.to(tl.float32) * g).to(tl.bfloat16, fp_downcast_rounding="rtne")
    do = (dy * g).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(DA + i, da, mask=valid)
    tl.store(DO + i, do, mask=valid)


def _check(dy, o, gate):
    _dense(dy, o)
    _dense(dy, gate)
    if not 0 < dy.numel() < 2**31:
        raise ValueError("Expected nonempty tensors with 32-bit indexing")
    _device(dy)


def _launch(dy, o, gate, da, do):
    n = dy.numel()
    return _backward[(triton.cdiv(n, _BLOCK),)](
        dy, o, gate, da, do, n, _BLOCK, **_FLAGS
    )


def launch(dy, o, gate, da, do):
    """Inspect the compiled kernel with preallocated detached output buffers."""
    _check(dy, o, gate)
    _dense(dy, da)
    _dense(dy, do)
    if torch.is_grad_enabled() or da.requires_grad or do.requires_grad:
        raise ValueError("Expected no-grad launch with detached outputs")
    for dst, sources in ((da, (dy, o, gate, do)), (do, (dy, o, gate))):
        if any(abs(dst.data_ptr() - src.data_ptr()) < dst.nbytes for src in sources):
            raise ValueError("Expected disjoint output buffers")
    return _launch(dy, o, gate, da, do)


def fused(dy, o, gate):
    """Return (da, do) for the probe's once-differentiable autograd boundary."""
    _check(dy, o, gate)
    da, do = torch.empty_like(dy), torch.empty_like(o)
    _launch(dy, o, gate, da, do)
    return da, do
