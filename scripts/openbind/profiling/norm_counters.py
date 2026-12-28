"""One dense 768-token normalization replay. See norm_counters.sh for acquisition."""

import argparse
import json
from pathlib import Path

ARMS = ("direct", "grad")
MAX_RUNS = {"nsys": 1, "ncu": 8}


def begin(arm, tool):
    """Bound and count actual application invocations, including NCU replays."""
    path = Path(f"{arm}.{tool}.runs")
    with path.open("a+") as log:
        log.seek(0)
        rows = log.read().splitlines()
        if len(rows) >= MAX_RUNS[tool] or any(row != "start ok" for row in rows):
            raise RuntimeError("Incomplete or excessive profile repetitions")
        log.write("start ")
    return path


def profile(fn, case):
    import torch

    from scripts.openbind.profiling.check_pair_norm import check_state, exact, rng

    x = case.x.bfloat16().detach().requires_grad_()
    args = x, case.weight, case.bias
    dy = case.grad.bfloat16()
    if not (exact(x.float(), case.x) and exact(dy.float(), case.grad)):
        raise ValueError("Unexpected BF16 conversion")
    protected = (*args, dy)
    saved = [v.detach().clone() for v in protected]
    state = rng(x.device)

    # Warm this exact layout, gradient mask and allocator before recording.
    for _ in range(4):
        y = fn(*args, case.eps)
        reference = (y.detach(), *torch.autograd.grad(y, args, dy))
        del y
    torch.cuda.synchronize()
    runtime = torch.cuda.cudart()
    torch.cuda.check_error(runtime.cudaProfilerStart())
    try:
        with torch.cuda.nvtx.range("forward"):
            y = fn(*args, case.eps)
        with torch.cuda.nvtx.range("backward"):
            grads = torch.autograd.grad(y, args, dy)
        torch.cuda.synchronize()
    finally:
        torch.cuda.check_error(runtime.cudaProfilerStop())
    result = (y.detach(), *grads)
    if not all(
        v.is_contiguous() and torch.isfinite(v).all() and exact(v, ref)
        for v, ref in zip(result, reference, strict=True)
    ):
        raise ValueError("Profiled result differs from warmup")
    check_state(protected, saved, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    parser.add_argument("--profile", choices=ARMS)
    parser.add_argument("--tool", choices=MAX_RUNS)
    options = parser.parse_args()
    if bool(options.profile) != bool(options.tool):
        parser.error("Select both the profiler and the arm")
    if options.profile:
        path = begin(options.profile, options.tool)

    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind.profiling.check_pair_norm import run, unpack
    from scripts.openbind.profiling.pair_norm_bf16 import pair_norm_bf16
    from scripts.openbind.profiling.pair_norm_grad import pair_norm_grad

    _configure_torch_backend()
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    if (
        torch.cuda.get_device_name() != "NVIDIA H100 80GB HBM3"
        or torch.cuda.get_device_capability() != (9, 0)
        or torch.__version__ != "2.10.0+cu128"
    ):
        raise ValueError("Unexpected runtime")
    case = unpack(torch.load(options.capture, weights_only=True, map_location="cuda:0"))
    if case.x.shape[1] != 768:
        raise ValueError("Expected the 768-token capture")
    if options.profile:
        profile(pair_norm_bf16 if options.profile == "direct" else pair_norm_grad, case)
        with path.open("a") as log:
            log.write("ok\n")
        return
    result = run(case, pair_norm_grad, False, direct_control=pair_norm_bf16)
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result["within_tolerance"]:
        raise ValueError("Gradient check failed before profiling")


if __name__ == "__main__":
    main()
