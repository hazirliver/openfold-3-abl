"""Profile one synthetic residual forward. See residual_counters.sh for acquisition."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

from scripts.openbind.profiling import check_residual_bf16 as probe

ARMS = tuple(f"{layout}-{arm}" for layout in probe.LAYOUTS for arm in probe.ARMS)
MAX_RUNS = {"nsys": 1, "ncu": 8}
TOKENS = 768
STRIDES = ("residual_stride", "update_stride", "output_stride", "upstream_stride")


def case(stem, n):
    meta = probe.case_metadata(n, stem.split("-")[0], "plain")
    return dict(
        arm=stem,
        **{key: meta[key] for key in STRIDES},
        exact=1,
        gradients_exact=1,
        finite=1,
        rng_unchanged=1,
        inputs_unchanged=1,
    )


def report(mask_nonzero, cases):
    meta = probe.metadata()
    fields = ("tokens", "device", "torch", "seed", "dropout", "shape", "mask_shape")
    return dict(
        **{key: meta[key] for key in fields},
        mask_nonzero=mask_nonzero,
        warmup=probe.WARMUP,
        cases=cases,
    )


def validate(row):
    """Require the exact preflight schema without importing torch or Triton."""
    if type(row) is not dict:
        raise ValueError("Expected a residual preflight report")
    count = row.get("mask_nonzero")
    if type(count) is not int or not 0 < count < TOKENS * 128:
        raise ValueError("Invalid shared dropout mask")
    expected = report(count, [case(arm, TOKENS) for arm in ARMS])
    if json.dumps(row, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True
    ):
        raise ValueError("Unexpected residual preflight")
    return row


def begin(arm, tool):
    """Bound actual invocations and reject incomplete application replays."""
    if arm not in ARMS or tool not in MAX_RUNS:
        raise ValueError("Invalid profile selection")
    path = Path(f"{arm}.{tool}.runs")
    with path.open("a+") as log:
        log.seek(0)
        rows = log.read().splitlines()
        if len(rows) >= MAX_RUNS[tool] or any(row != "start ok" for row in rows):
            raise RuntimeError("Incomplete or excessive profile repetitions")
        log.write("start ")
    return path


def inputs(n, device):
    """Draw once. Layouts differ only by views of the residual and upstream."""
    import torch

    torch.manual_seed(42)
    x = torch.randn(1, n, n, 128, dtype=torch.bfloat16, device=device)
    update = torch.randn_like(x, requires_grad=True)
    dy = torch.randn_like(x)
    mask = torch.nn.Dropout(0.25).train()(x.new_ones((1, 1, n, 128)))
    return x, update, dy, mask


@contextmanager
def capture():
    import torch

    runtime = torch.cuda.cudart()
    torch.cuda.synchronize()
    torch.cuda.check_error(runtime.cudaProfilerStart())
    try:
        with torch.cuda.nvtx.range("forward"):
            yield
        torch.cuda.synchronize()
    finally:
        torch.cuda.check_error(runtime.cudaProfilerStop())


def native(x, update, mask):
    product = update * mask
    return x + product


def check(stem, data, *, profile=False):
    import torch

    from scripts.openbind.profiling.residual_bf16 import residual_bf16

    probe.require(stem in ARMS)
    layout, arm = stem.split("-")
    x, update, dy, mask = data
    if layout == "transposed":
        x, dy = x.transpose(1, 2), dy.transpose(1, 2)
    x = x.detach().requires_grad_()
    n = x.size(1)
    meta = case(stem, n)
    protected = x, update, dy, mask
    saved = tuple(v.detach().clone() for v in protected)
    initial = probe.state(x.is_cuda)
    with torch.no_grad():
        expected = (x + update * mask, dy, dy * mask)
    forward = native if arm == "native" else residual_bf16
    for _ in range(probe.WARMUP):
        forward(x, update, mask)
    with capture() if profile else nullcontext():
        y = forward(x, update, mask)

    # Backpropagation, equality tests and host reads stay outside both profilers.
    result = (y.detach(), *torch.autograd.grad(y, (x, update), dy))
    for key, value in zip(STRIDES, (x, update, y, dy), strict=True):
        probe.require(list(value.stride()) == meta[key])
    probe.require(all(torch.isfinite(v).all().item() for v in (*protected, *result)))
    probe.same(result, expected)
    probe.same(protected, saved)
    probe.same(initial, probe.state(x.is_cuda))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=ARMS)
    parser.add_argument("--tool", choices=MAX_RUNS)
    options = parser.parse_args()
    if bool(options.profile) != bool(options.tool):
        parser.error("Select both the profiler and the arm")
    if options.profile:
        path = begin(options.profile, options.tool)

    import torch

    torch.cuda.set_device(0)
    probe.require(torch.cuda.get_device_name(0) == probe.H100)
    probe.require(torch.cuda.get_device_capability(0) == (9, 0))
    probe.require(torch.__version__ == probe.metadata()["torch"])
    data = inputs(TOKENS, "cuda")
    count = torch.count_nonzero(data[-1]).item()
    if options.profile:
        preflight = validate(json.loads(Path("check.log").read_bytes()))
        probe.require(count == preflight["mask_nonzero"])
        check(options.profile, data, profile=True)
        with path.open("a") as log:
            log.write("ok\n")
        return
    row = report(count, [check(stem, data) for stem in ARMS])
    print(json.dumps(validate(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
