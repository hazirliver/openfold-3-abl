"""Isolated SM90 pair transition and bandwidth screen. Synthetic inputs only.

Matrix-only arms use precomputed operands. End-to-end arms include the
producer and scale management. The approximate precision arm never touches
the model or its weights. Keep the comparison against fused BF16 separate.
"""

import itertools
import json
import math
import os
from pathlib import Path
from statistics import median

M, K, N = 768 * 768, 512, 128
BLOCK = 1024
MAIN = ("eager", "fused", "fp8")
MM = ("bf16_mm", "fp8_mm")
MEMORY = ("copy", "layout", "cast")
ARMS = (*MAIN, *MM, *MEMORY)
WARMUP = 4
ORDERS = list(itertools.permutations(MAIN)) * 4


def require(ok):
    if not ok:
        raise ValueError("Invalid gate benchmark")


def summarize(rows):
    result = {}
    for key in ARMS:
        values = [x["ms"][key] for x in rows]
        require(len(values) == 24 and all(math.isfinite(x) and x > 0 for x in values))
        result[key] = dict(median_ms=median(values))
    for base, trial in (("eager", "fused"), ("fused", "fp8"), MM):
        delta = [x["ms"][base] - x["ms"][trial] for x in rows]
        result[trial].update(
            base=base, paired_saved_ms=median(delta), faster=sum(x > 0 for x in delta)
        )
    for mode, size in (
        ("copy", 4 * M * K),
        ("cast", 6 * M * 128),
        ("layout", 4 * M * 128),
    ):
        result[mode]["logical_gb_s"] = size / (result[mode]["median_ms"] * 1e6)
    for mode in MM:
        result[mode]["tflops"] = 2 * M * N * K / (result[mode]["median_ms"] * 1e9)
    return result


def validate(row):
    require(row["torch"] == "2.10.0+cu128" and row["gpu"] == "NVIDIA H100 80GB HBM3")
    require(
        row["shape"] == [M, K, N] and row["block"] == BLOCK and row["warmup"] == WARMUP
    )
    require(row["summary"] == summarize(row["samples"]))
    for sample, order in zip(row["samples"], ORDERS, strict=True):
        require(sample["order"] == list(order) and set(sample["ms"]) == set(ARMS))
    checks = row["checks"]
    require([x["seed"] for x in checks] == [433, 434])
    for check in checks:
        require(0 <= check["saturated"] <= M * K and 0 < check["scale"] < 1)
        require(0 < check["produced_amax"] < 1e4)
        for mode in ("fused", "fp8"):
            errors = check[mode]
            require(set(errors) == {"gate", "output", "da", "db", "dw"})
            require(all(math.isfinite(v) and 0 <= v < 1e4 for v in errors.values()))
    return row


def measure(torch, gate):
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    )
    require(torch.__version__ == "2.10.0+cu128")
    bf, fp = torch.bfloat16, torch.float8_e4m3fn

    def empty(*shape, dtype=bf):
        return torch.empty(*shape, device="cuda", dtype=dtype)

    a, b, out, packed = empty(M, K), empty(M, K), empty(M, K), empty(M, K, dtype=fp)
    weights, dy = empty(N, K), empty(M, N)
    memcopy = empty(M, K)
    castout, layoutout = empty(M, 128, dtype=torch.float32), empty(M, 128)
    source = a.view(-1)[: M * 128].view(M, 128)
    permuted = source.view(768, 4, 768, 32).transpose(1, 2)
    blocks = M * K // BLOCK
    partial = empty(blocks, dtype=torch.float32)
    require(blocks * BLOCK == a.numel() and a.stride() == (K, 1))

    def scales(x):
        return (x.abs().amax().float().reshape(1) / 448).clamp_min(1e-10)

    def eager():
        return torch.nn.functional.silu(a) * b

    def fused():
        gate[(blocks,)](a, b, out, scale, partial, False, BLOCK)
        return out

    def low():
        gate[(blocks,)](a, b, packed, scale, partial, True, BLOCK)
        next_scale = partial.amax().reshape(1).clamp_min(1e-8) / 448
        sw = scales(weights)
        wp = (weights.float() / sw).clamp(-448, 448).to(fp)
        return packed, wp, sw, next_scale

    def mm8(x, w, sx, sw):
        return torch._scaled_mm(x, w.T, sx, sw, out_dtype=bf, use_fast_accum=False)

    def relative(x, y):
        return (
            (x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-12)
        ).item()

    def grads(x, w):
        # Explicit straight-through surrogate for the rounded operands.
        grad = dy @ w
        u = torch.nn.functional.silu(a)
        return dict(
            da=torch.ops.aten.silu_backward.default(grad * b, a),
            db=grad * u,
            dw=dy.T @ x,
        )

    torch.manual_seed(432)
    a.normal_()
    b.normal_()
    scale = scales(eager())
    checks = []
    for seed in (433, 434):
        torch.manual_seed(seed)
        a.normal_()
        b.normal_()
        dy.normal_()
        weights.normal_(std=K**-0.5)
        ref = eager()
        y = ref @ weights.T
        g = grads(ref, weights)
        f = fused()
        x, w, sw, proposed = low()
        require(torch.equal(partial.amax(), f.abs().amax().float()))
        record = dict(
            seed=seed,
            scale=scale.item(),
            produced_amax=partial.amax().item(),
            saturated=(f.float().abs() > 448 * scale).sum().item(),
        )
        for key, x0, w0, y0 in (
            ("fused", f, weights, f @ weights.T),
            (
                "fp8",
                (x.float() * scale).to(bf),
                (w.float() * sw).to(bf),
                mm8(x, w, scale, sw),
            ),
        ):
            estimate = grads(x0, w0)
            record[key] = dict(
                gate=relative(ref, x0),
                output=relative(y, y0),
                **{k: relative(g[k], v) for k, v in estimate.items()},
            )
        checks.append(record)
        scale = proposed
        del g, estimate, ref, y, x0, w0, y0

    # Carry forward the previous tile's scale. Prepacked MM uses distinct
    # storage so it cannot inherit an end-to-end arm's output by aliasing.
    x, w, sw, _ = low()
    static = x.clone()
    static_scale = scale.clone()

    def delayed():
        x, w, sw, next_scale = low()
        result = mm8(x, w, scale, sw)
        scale.copy_(next_scale)
        return result

    operations = dict(
        eager=lambda: eager() @ weights.T,
        fused=lambda: fused() @ weights.T,
        fp8=delayed,
        bf16_mm=lambda: out @ weights.T,
        fp8_mm=lambda: mm8(static, w, static_scale, sw),
        copy=lambda: memcopy.copy_(a),
        cast=lambda: castout.copy_(source),
        layout=lambda: layoutout.view(768, 768, 4, 32).copy_(permuted),
    )
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for j, order in enumerate(ORDERS[:WARMUP] + ORDERS):
        ms = {}
        others = (*MM, *MEMORY)
        for key in (*order, *(others if j % 2 == 0 else others[::-1])):
            start.record()
            operations[key]()
            end.record()
            end.synchronize()
            ms[key] = start.elapsed_time(end)
        if j >= WARMUP:
            samples.append(dict(order=list(order), ms=ms))
    require(torch.equal(memcopy, a) and torch.equal(castout, source.float()))
    require(torch.equal(layoutout.view(768, 768, 4, 32), permuted))
    return validate(
        dict(
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(0),
            job=int(os.environ["SLURM_JOB_ID"]),
            shape=[M, K, N],
            block=BLOCK,
            warmup=WARMUP,
            checks=checks,
            samples=samples,
            summary=summarize(samples),
        )
    )


if __name__ == "__main__":
    import torch
    from gate_kernel import gate

    result = measure(torch, gate)
    with Path("metrics.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
