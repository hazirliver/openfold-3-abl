"""One-GPU TPF shadow delta replay. Pass an attention.pt file or --offline."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl

CROPS = (384, 640, 768)
ARMS = ("stock", "specialized")
WARPS = 8


@triton.jit
def _shadow_delta(DY, Y, Residual, Delta, N: tl.constexpr):
    # Eight warps each cover one 32-channel head. Each CTA reads two queries
    # consecutively from [1, N, N, 4, 32] then stores stats in [1, N, 4, N].
    outer = tl.program_id(1)
    query = tl.program_id(0) * 2
    row = tl.arange(0, 8)
    idx = ((outer * N + query) * 4 + row[:, None]) * 32 + tl.arange(0, 32)[None, :]
    grad = tl.load(DY + idx).to(tl.float32)
    output = tl.load(Y + idx).to(tl.float32)
    residual = tl.load(Residual + idx).to(tl.float32)
    delta = tl.sum(grad * (output + residual), axis=1)
    dest = (outer * 4 + row % 4) * N + query + row // 4
    # Retain the 2D distribution through the store to avoid cross-warp staging.
    lane = tl.arange(0, 32)[None, :]
    tl.store(Delta + dest[:, None] + lane, delta[:, None], mask=lane == 0)


def launch(dy, output, residual, delta):
    n = dy.shape[2]
    if (
        n not in CROPS
        or delta.shape != (1, n, 4, n)
        or delta.dtype != torch.float32
        or not delta.is_contiguous()
        or not delta.is_cuda
        or any(
            t.shape != (1, n, n, 4, 32)
            or t.dtype != torch.bfloat16
            or t.device != delta.device
            or not t.is_contiguous()
            for t in (dy, output, residual)
        )
    ):
        raise ValueError("Unsupported shadow delta inputs")
    _shadow_delta[(n // 2, n)](
        dy, output, residual, delta, n, num_warps=WARPS, enable_fp_fusion=False
    )


def compile_only(n):
    """Inspect Hopper PTX without a GPU. Execution still requires parity checks."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    code = triton.compile(
        ASTSource(
            fn=_shadow_delta,
            signature={
                "DY": "*bf16",
                "Y": "*bf16",
                "Residual": "*bf16",
                "Delta": "*fp32",
                "N": "constexpr",
            },
            constexprs={"N": n},
            attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
        ),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": WARPS, "enable_fp_fusion": False},
    )
    ptx = code.asm["ptx"]
    shuffles = [
        int(value)
        for value in re.findall(
            r"shfl\.sync\.bfly\.b32\s+[^,]+,\s*[^,]+,\s*(\d+),\s*31,\s*-1;", ptx
        )
    ]
    if shuffles != [16, 8, 4, 2, 1] or code.metadata.shared or "fma." in ptx:
        raise ValueError("Unexpected warp reduction")
    return dict(crop=n, target="sm90", warp_shuffles=shuffles, shared_bytes=0)


def check_parity(reference, candidate):
    """Require finite values and zero numeric differences through backward."""
    labels = ("delta", "output", "dq", "dk", "dv", "dbias")
    for name, a, b in zip(labels, reference, candidate, strict=True):
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Nonfinite {name}")
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{name} mismatch")
    return list(labels)


def measure(attn, modules, forward, backward, inputs):
    """Compare warmed direct launches and complete eager provider calls."""
    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    results = {}
    for scope in ("delta", "attention"):
        samples = {arm: [] for arm in ARMS}
        columns = ["delta"] if scope == "delta" else ["forward", "backward", "total"]
        for i in range(24):
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                module = modules[arm]
                # Process-local substitution for this one backward invocation.
                # Apply both substitutions outside the timed region.
                with patch.object(attn, "_DELTA", module):
                    start.record()
                    if scope == "delta":
                        module.turbopairformer_triangle_delta_shadow_out(*inputs)
                    else:
                        y = forward()
                        middle.record()
                        grads = backward(y)
                    end.record()
                    end.synchronize()
                    row = [start.elapsed_time(end)]
                    if scope == "attention":
                        row = [
                            start.elapsed_time(middle),
                            middle.elapsed_time(end),
                            *row,
                        ]
                        del y, grads
                    if not all(math.isfinite(x) and x > 0 for x in row):
                        raise ValueError("Invalid CUDA timing")
                    if i >= 4:
                        samples[arm].append(row)
        results[scope] = dict(
            columns_ms=columns,
            samples_ms=samples,
            median_ms={
                arm: [statistics.median(col) for col in zip(*rows, strict=True)]
                for arm, rows in samples.items()
            },
        )
    return results


def run(case):
    import turbopairformer as api
    from turbopairformer import _triangle_attention as attn

    from scripts.openbind.profiling.hopper_attention import tensors

    q, k, v, mask, bias = tensors(case)
    n = q.shape[1]
    if api.__version__ != "0.1.3.post1":
        raise ValueError("Use TPF 0.1.3.post1")
    supported, reason = api.is_triangle_attention_supported(q, k, v, mask, bias)
    if not supported:
        raise ValueError(reason)
    if not attn.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"):
        raise ValueError("The SR shadow path is required")

    def forward():
        with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
            return api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)

    def backward(y):
        return torch.autograd.grad(y, (q, k, v, bias), case["grad"])

    def evaluate(module):
        calls = []

        def observe(*args):
            # Poison the destination to catch any missing store.
            args[-1].fill_(float("nan"))
            module.turbopairformer_triangle_delta_shadow_out(*args)
            calls.append(tuple(x.detach() for x in args))

        probe = SimpleNamespace(turbopairformer_triangle_delta_shadow_out=observe)
        with patch.object(attn, "_DELTA", probe):
            y = forward()
            grads = backward(y)
        if len(calls) != 1:
            raise ValueError("Expected one shadow delta launch")
        return calls[0], (calls[0][-1], y.detach(), *grads)

    stock = attn._delta_extension()
    specialized = SimpleNamespace(turbopairformer_triangle_delta_shadow_out=launch)
    inputs, baseline = evaluate(stock)
    _, candidate = evaluate(specialized)
    parity = check_parity(baseline, candidate)
    del _, baseline, candidate
    torch.cuda.synchronize()
    timings = measure(
        attn, dict(stock=stock, specialized=specialized), forward, backward, inputs
    )
    return dict(
        crop=n,
        step=case["step"],
        tpf=api.__version__,
        torch=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
        exact_numeric_parity=parity,
        protocol="4 warmup pairs then 20 alternating CUDA event pairs, stock first",
        timings=timings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("capture", nargs="?", type=Path)
    mode.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline:
        print(json.dumps([compile_only(n) for n in CROPS]))
        return

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Use the qualified H100 runtime")
    torch.set_float32_matmul_precision("high")
    with args.capture.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        result = run(torch.load(source, weights_only=True, map_location="cuda:0"))
    print(json.dumps(dict(input_sha256=digest, **result), allow_nan=False))


if __name__ == "__main__":
    main()
