"""Replay a captured operation using original views and upstream gradient."""
# Configure the Torch backend before importing OF3 layers.
# ruff: noqa: E402

import json
import sys
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten

from openfold3.entry_points.import_utils import _configure_torch_backend

_configure_torch_backend()
torch.cuda.set_device(0)
torch.set_float32_matmul_precision("high")
from openfold3.core.model.layers.triangular_multiplicative_update import (
    _cueq_triangle_mult,
)
from openfold3.core.model.primitives.attention import _cueq_triangle_attn

path = Path(sys.argv[1])
case = torch.load(path, weights_only=True, map_location="cuda:0")
fn = {
    "attention": _cueq_triangle_attn,
    "multiply": _cueq_triangle_mult,
    "norm": torch.nn.functional.layer_norm,
}[path.stem]
from types import SimpleNamespace

from openfold3.core.model.layers.triangular_multiplicative_update import (
    BaseTriangleMultiplicativeUpdate,
)
from openfold3.core.model.primitives.attention import _attention, _triton_evo_attn


def combine(outgoing, *a, **kw):
    return BaseTriangleMultiplicativeUpdate._combine_projections(
        SimpleNamespace(_outgoing=outgoing), *a, **kw
    )


fn = {
    "_attention": _attention,
    "_triton_evo_attn": _triton_evo_attn,
    "_combine_projections": combine,
}.get(case["label"], fn)
args = case["args"]
kw = case["kwargs"]
inputs = [
    t for t in tree_flatten((args, kw))[0] if torch.is_tensor(t) and t.requires_grad
]


def call():
    with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
        return fn(*args, **kw)


def backward(y):
    return torch.autograd.grad(y, inputs, case["grad"], allow_unused=True)


y = call()
torch.testing.assert_close(y, case["output"], rtol=0, atol=0)
ref = backward(y)
assert all(t is None or torch.isfinite(t).all() for t in ref)
print(
    json.dumps(
        dict(
            label=case["label"],
            step=case["step"],
            shape=list(y.shape),
            grad_norm=case["grad"].float().norm().item(),
            inputs=[(list(t.shape), list(t.stride()), str(t.dtype)) for t in inputs],
        )
    ),
    flush=True,
)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
with torch.cuda.nvtx.range("forward"):
    y = call()
with torch.cuda.nvtx.range("backward"):
    grads = backward(y)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
for a, b in zip(ref, grads, strict=True):
    torch.testing.assert_close(a, b, rtol=0.02, atol=1e-3)
print("replay verified")
