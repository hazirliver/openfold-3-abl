"""Compare the stock and fused 128 → 512 → 128 PairFormer transition.

Run with --hopper --tokens 640 for a synthetic H100 screen. With no arguments
exercise dispatch and checkpointing on CPU using a simulated SiLU product.
Both paths use one backward per fresh graph, as the fused backward reuses its
private projection buffers for gradients. No retained graphs are supported.
"""

import argparse
import copy
import json
import math
from contextlib import nullcontext
from functools import partial
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from openfold3.core.model.layers.transition import SwiGLUTransition
from openfold3.core.model.primitives import activations

ARMS = ["native", "fused"]
LIMIT = 0.02  # Synthetic relative L2 smoke guard, not a training quality test.
WARMUP = 4
PAIRS = 20


class CpuProduct(torch.autograd.Function):
    """Simulate the Triton kernel's FP32 intermediates and buffer reuse."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return (torch.nn.functional.silu(a.float()) * b).to(a.dtype)

    @staticmethod
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        x = a.float()
        sigmoid = x.sigmoid()
        silu = x * sigmoid
        a.copy_(dc * (silu * (1 - sigmoid) + sigmoid) * b)
        b.copy_(dc * silu)
        return a, b


def build(device):
    native = SwiGLUTransition(c_in=128, n=4).to(device).train()
    with torch.no_grad():
        # The default zero final projection would hide activation errors.
        for p in native.parameters():
            if p.ndim == 2:
                p.normal_(std=p.shape[1] ** -0.5)
    fused = copy.deepcopy(native)
    fused.swiglu.forward = partial(fused.swiglu.forward, use_kernel=True)
    return dict(native=native, fused=fused)


def step(layer, x, mask, upstream):
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        y = checkpoint(layer, x, mask, use_reentrant=False)
    grads = torch.autograd.grad(y, (x, *layer.parameters()), upstream)
    return y.detach(), *grads


def evaluate(layer, x, mask, upstream, expected):
    params = dict(layer.named_parameters())
    shared = (x, mask, upstream, *params.values())
    copies = [t.detach().clone() for t in shared]
    # Each call, including recomputation, must own disjoint projection buffers.
    # Keep them alive for this check only so that addresses cannot be recycled.
    protected = {t.untyped_storage().data_ptr() for t in shared}
    projections = []
    product = activations.LigerSiLUMulFunction

    class Observed:
        @staticmethod
        def apply(a, b):
            for t in (a, b):
                ptr = t.untyped_storage().data_ptr()
                if ptr in protected or not t.is_contiguous():
                    raise ValueError("Expected independent contiguous projections")
                if t.shape != (*x.shape[:-1], 512) or t.dtype != torch.bfloat16:
                    raise ValueError("Expected width-512 BF16 inputs to SiLU")
                protected.add(ptr)
            projections.append((a, b))
            return product.apply(a, b)

    with patch.object(activations, "LigerSiLUMulFunction", Observed):
        values = step(layer, x, mask, upstream)
    if len(projections) != expected:
        raise ValueError("Unexpected fused dispatch count including recomputation")
    if any(not torch.equal(t, c) for t, c in zip(shared, copies, strict=True)):
        raise ValueError("Mutated input, mask, upstream gradient or parameter")
    if any(torch.count_nonzero(t[mask == 0]) for t in values[:2]):
        raise ValueError("Nonzero padded output or input gradient")
    names = ("output", "input", *params)
    for name, t, target in zip(
        names, values, (upstream, x, *params.values()), strict=True
    ):
        if t.shape != target.shape or t.dtype != target.dtype:
            raise ValueError(f"Unexpected shape or dtype of {name}")
        if not torch.isfinite(t).all() or not torch.count_nonzero(t):
            raise ValueError(f"Nonfinite or degenerate {name}")
    return dict(zip(names, values, strict=True)), len(projections)


def errors(reference, other):
    if reference.keys() != other.keys():
        raise ValueError("Gradient names changed")
    relative, absolute = {}, {}
    for name, tensor in reference.items():
        a = tensor.float()
        delta = a - other[name].float()
        relative[name] = (delta.norm() / a.norm()).item()
        absolute[name] = delta.abs().max().item()
        if not math.isfinite(relative[name]) or not math.isfinite(absolute[name]):
            raise ValueError(f"Nonfinite comparison for {name}")
    return relative, absolute


def check(layers, x, mask, upstream):
    reference, native = evaluate(layers["native"], x, mask, upstream, 0)
    repeat, _ = evaluate(layers["native"], x, mask, upstream, 0)
    noise, _ = errors(reference, repeat)
    del repeat
    other, fused = evaluate(layers["fused"], x, mask, upstream, 2)
    relative, absolute = errors(reference, other)
    # Preserve finite numerical failures for diagnosis alongside the timings.
    return dict(
        dispatch=dict(native=native, fused=fused),
        inputs_unchanged=True,
        masked_zero=True,
        native_repeat_l2=noise,
        relative_l2=relative,
        max_abs=absolute,
        exact=max(absolute.values()) == 0,
        within_tolerance=max(*noise.values(), *relative.values()) <= LIMIT,
        limit=LIMIT,
    )


def measure(layers, x, mask, upstream):
    rows = []
    for i in range(WARMUP + PAIRS):
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        times, peaks = {}, {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            result = step(layers[arm], x, mask, upstream)
            torch.cuda.synchronize()
            times[arm] = (perf_counter() - start) * 1000
            peaks[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
            del result
        rows.append(
            dict(order=order, warmup=i < WARMUP, wall_ms=times, extra_peak_mib=peaks)
        )
    measured = rows[WARMUP:]
    return dict(
        samples=rows,
        median_wall_ms={a: median(r["wall_ms"][a] for r in measured) for a in ARMS},
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in measured) for a in ARMS
        },
        median_paired_speedup=median(
            r["wall_ms"]["native"] / r["wall_ms"]["fused"] for r in measured
        ),
    )


def run(n, gpu, dtype):
    device = "cuda" if gpu else "cpu"
    layers = build(device)
    x = torch.randn(1, n, n, 128, dtype=dtype, device=device, requires_grad=True)
    valid = torch.ones(1, n, device=device)
    valid[:, -4:] = 0
    mask = valid[:, :, None] * valid[:, None, :]
    # Deliberately nonzero on padding. The FP32 mask promotes the output.
    upstream = torch.randn(x.shape, device=device)
    simulation = patch.object(
        activations, "LigerSiLUMulFunction", CpuProduct, create=True
    )
    with nullcontext() if gpu else simulation:
        checks = check(layers, x, mask, upstream)
    row = dict(
        scope="checkpointed pair SwiGLU",
        tokens=n,
        device=torch.cuda.get_device_name() if gpu else "cpu",
        torch=torch.__version__,
        matmul=torch.get_float32_matmul_precision(),
        simulated=not gpu,
        input_dtype=str(dtype).removeprefix("torch."),
        autocast="bfloat16",
        **checks,
    )
    if gpu:
        row.update(measure(layers, x, mask, upstream))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(128, 384, 640, 768))
    args = parser.parse_args()
    if not args.hopper and args.tokens is not None:
        parser.error("Use --tokens only with --hopper")
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        if torch.cuda.get_device_capability() != (9, 0):
            parser.error("Expected Hopper")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    n = (args.tokens or 640) if args.hopper else 16
    for dtype in (torch.float32, torch.bfloat16):
        print(json.dumps(run(n, args.hopper, dtype), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
