"""Test the paired forward and true backward for the BF16 SwiGLU probe."""

import json
import math
import os
from pathlib import Path
from statistics import median

M, K = 768 * 768, 512
ARMS = ("eager", "fused")
ORDERS = [list(order) for order in (ARMS, ARMS[::-1], ARMS[::-1], ARMS) * 6]


def require(ok):
    if not ok:
        raise ValueError("Inconsistent BF16 gate evidence")


def summary(samples):
    result = {}
    for k in ARMS:
        result[k] = list(map(median, zip(*(x[k] for x in samples), strict=True)))
    a, b = ARMS
    delta = [[r[a][j] - r[b][j] for r in samples] for j in range(3)]
    return dict(
        median_ms=result,
        saved_ms=list(map(median, delta)),
        faster=[sum(x > 0 for x in d) for d in delta],
    )


def validate(row):
    require(row["torch"] == "2.10.0+cu128" and row["gpu"] == "NVIDIA H100 80GB HBM3")
    require(row["shape"] == [M, K] and row["summary"] == summary(row["samples"]))
    require(row["saved_bytes"] == [6 * M * K, 4 * M * K])
    for key, n in (("grid", 65536), ("433", M * K), ("434", M * K)):
        check = row["checks"][key]
        require(len(check) == 3)
        for count, absolute, relative in check:
            require(type(count) is int and 0 <= count <= n)
            require(all(math.isfinite(t) and t >= 0 for t in (absolute, relative)))
            require(count or (absolute == relative == 0))
    for s, order in zip(row["samples"], ORDERS, strict=True):
        require(s["order"] == order)
        for k in ARMS:
            a, b, t = s[k]
            require(min(a, b, t) > 0 and math.isclose(a + b, t, abs_tol=0.002))
    return row


def run():
    import torch
    from gate_vjp import Gate

    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    )
    torch.manual_seed(432)

    def eager(a, b):
        return torch.nn.functional.silu(a) * b

    calls = dict(eager=eager, fused=Gate.apply)

    def compute(arm, a, b, g):
        output = calls[arm](a, b)
        return (output.detach(), *torch.autograd.grad(output, (a, b), g))

    def error(x, y):
        require(torch.isfinite(x).all() and torch.isfinite(y).all())
        count = torch.count_nonzero(x.view(torch.int16) != y.view(torch.int16)).item()
        if not count:
            return [0, 0.0, 0.0]
        u = x.float()
        diff = u - y.float()
        return [count, diff.abs().max().item(), (diff.norm() / u.norm()).item()]

    def check(a, b, g):
        versions = [t._version for t in (a, b, g)]
        rng = torch.cuda.get_rng_state()
        values = [compute(k, a, b, g) for k in ARMS]
        require(torch.equal(rng, torch.cuda.get_rng_state()))
        require(versions == [t._version for t in (a, b, g)])
        return [error(x, y) for x, y in zip(*values, strict=True)]

    # All finite BF16 activation encodings of magnitude <= 80 are covered.
    # Replace other values with zero, test signed zeros and clamp nothing.
    grid = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    grid = torch.where(grid.abs() <= 80, grid, 0.0).requires_grad_()
    ones = torch.ones_like(grid, requires_grad=True)
    checks = dict(grid=check(grid, ones, ones.detach()))

    def random():
        return torch.randn((M, K), device="cuda", dtype=torch.bfloat16)

    for seed in (433, 434):
        torch.manual_seed(seed)
        a = random().requires_grad_()
        b = random().requires_grad_()
        g = random()
        checks[str(seed)] = check(a, b, g)
    saved_bytes = []
    for key in ARMS:
        sizes = []

        def pack(t, sizes=sizes):
            sizes.append(t.nbytes)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            compute(key, a, b, g)
        saved_bytes.append(sum(sizes))

    start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    rows = []
    for i, order in enumerate(ORDERS[:4] + ORDERS):
        r = dict(order=order)
        for arm in order:
            start.record()
            y = calls[arm](a, b)
            mid.record()
            grads = torch.autograd.grad(y, (a, b), g)
            end.record()
            end.synchronize()
            r[arm] = [
                start.elapsed_time(mid),
                mid.elapsed_time(end),
                start.elapsed_time(end),
            ]
            del y, grads
        if i >= 4:
            rows.append(r)
    return validate(
        dict(
            job=int(os.environ["SLURM_JOB_ID"]),
            gpu=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
            shape=[M, K],
            checks=checks,
            saved_bytes=saved_bytes,
            samples=rows,
            summary=summary(rows),
        )
    )


if __name__ == "__main__":
    with Path("metrics.json").open("x") as f:
        json.dump(run(), f, allow_nan=False)
