"""Synthetic SM90 gate retaining the original FP32 weight across backward.

The cast used for dX is transient. It can be released before the BF16 dW
allocation, then the dA storage can be released before dW widens to FP32.
Measure the actual CUDA peak in each mode, including checkpoint replay.
"""

import torch

from scripts.openbind.profiling import output_gate, output_gate_vjp


class _Leaf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, o, w, config, save):
        out = torch.empty_like(x)
        gate = torch.empty_like(x) if save else None
        output_gate._launch(x, o, w.bfloat16(), out, config, gate)
        if save:
            ctx.save_for_backward(x, o, w, gate)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, o, w, gate = ctx.saved_tensors
        with torch.autocast(dy.device.type, enabled=False):
            da, do = output_gate_vjp.fused(dy, o, gate)
            rows = da.view(-1, 128)
            dx = rows.mm(w.bfloat16()).view_as(x) if ctx.needs_input_grad[0] else None
            dw = rows.t().mm(x.view(-1, 128)) if ctx.needs_input_grad[2] else None
            del rows, da
            if dw is not None:
                dw = dw.float()
        return dx, do, dw, None, None


def project(x, o, w, config="m64n128k128"):
    """Run the isolated gate projection with a first-order FP32 weight gradient."""
    output_gate._layout(x, o, w)
    with torch.autocast(x.device.type, enabled=False):
        return _Leaf.apply(x, o, w, config, output_gate._save(x, o, w))
