"""Replay captured OF3 attention on one H100. No optimizer or distributed work."""

import argparse
import json
import math
import statistics
from pathlib import Path


def tensors(case):
    """Reject a different operator, scaling, crop or incomplete backward capture."""
    import torch

    if case["label"] != "_cueq_triangle_attn" or case["step"] != 236:
        raise ValueError("Expected cuEq triangle attention at update 236")
    q, k, v, (mask, bias) = case["args"]
    n = q.shape[1]
    if (
        n not in (384, 640, 768)
        or any(x.shape != (1, n, 4, n, 32) for x in (q, k, v))
        or mask.shape != (1, n, 1, 1, n)
        or bias.shape != (1, 1, 4, n, n)
        or mask.requires_grad
        or any(not x.requires_grad for x in (q, k, v, bias))
        or case["kwargs"] != {"scale": 1 / math.sqrt(32)}
        or case["output"].shape != (1, n, n, 4, 32)
        or case["grad"].shape != case["output"].shape
    ):
        raise ValueError("Mismatched capture")
    if not torch.isfinite(case["grad"]).all() or not case["grad"].any():
        raise ValueError("Invalid incoming gradient")
    return q, k, v, mask, bias


def run(case, profile):
    import torch
    import turbopairformer as api

    from openfold3.core.model.primitives.attention import _cueq_triangle_attn

    q, k, v, mask, bias = tensors(case)
    if api.__version__ != "0.1.3.post1":
        raise ValueError("Use TPF 0.1.3.post1")
    supported, reason = api.is_triangle_attention_supported(q, k, v, mask, bias)
    if not supported:
        raise ValueError(reason)

    def forward(arm):
        with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
            if arm == "cueq":
                return _cueq_triangle_attn(*case["args"], **case["kwargs"])
            return api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)

    def backward(y):
        return torch.autograd.grad(y, (q, k, v, bias), case["grad"])

    def evaluate(arm):
        y = forward(arm)
        return y.detach(), *backward(y)

    reference = evaluate("cueq")
    torch.testing.assert_close(reference[0], case["output"], atol=0, rtol=0)
    other = evaluate("turbo")
    for a, b in zip(other, evaluate("turbo"), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    errors = {}
    for label, a, b in zip(
        ("output", "dq", "dk", "dv", "dbias"), reference, other, strict=True
    ):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"Shape or dtype changed for {label}")
        denom = a.float().norm().item()
        if not math.isfinite(denom) or denom == 0:
            raise ValueError(f"Degenerate reference for {label}")
        errors[label] = (a.float() - b.float()).norm().item() / denom
    print(
        json.dumps(
            dict(crop=q.shape[1], step=case["step"], relative_l2=errors),
            allow_nan=False,
        ),
        flush=True,
    )
    # Broad screening guard only. Do not interpret as training equivalence.
    if max(errors.values()) > 0.05:
        raise ValueError("Cross-provider relative L2 exceeds 5% smoke guard")
    del reference, other
    torch.cuda.synchronize()
    if profile:
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("forward"):
            y = forward(profile)
        with torch.cuda.nvtx.range("backward"):
            grads = backward(y)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        if not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("Nonfinite profiled gradient")
        return

    # Alternating, sequential event measurements with the original views.
    samples = {"cueq": [], "turbo": []}
    for i in range(24):
        for arm in ("cueq", "turbo") if i % 2 == 0 else ("turbo", "cueq"):
            start, middle, end = (
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            )
            start.record()
            y = forward(arm)
            middle.record()
            grads = backward(y)
            end.record()
            end.synchronize()
            if i >= 4:
                samples[arm].append(
                    [
                        start.elapsed_time(middle),
                        middle.elapsed_time(end),
                        start.elapsed_time(end),
                    ]
                )
            del y, grads
    for arm, rows in samples.items():
        medians = [statistics.median(col) for col in zip(*rows, strict=True)]
        print(
            json.dumps(
                dict(arm=arm, median_ms=medians, samples_ms=rows), allow_nan=False
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--profile", choices=("cueq", "turbo"))
    args = parser.parse_args()
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("Use the qualified H100 runtime")
    torch.set_float32_matmul_precision("high")
    run(
        torch.load(args.capture, weights_only=True, map_location="cuda:0"), args.profile
    )


if __name__ == "__main__":
    main()
