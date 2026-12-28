"""Replay an archived N04, N05 or N06 norm.pt on one H100.

The original recycle input was detached. Enable its gradient in both arms
to model a differentiated pair block. Layout 1 swaps the two token axes of
the input, saved output and upstream gradient without materializing copies.
Layout 2 keeps the same logical values but materializes the upstream gradient
before timing to isolate the shared cost of a strided gradient in backward.
CUDA event times include any stream gaps during autograd dispatch.
"""

import inspect
import json
import math
import random
import sys
from statistics import median
from typing import NamedTuple

import torch
from torch.nn.functional import layer_norm

# h100-20261223/exports/details/N0{4,5,6}.json, update 236, rank 0.
GRAD_NORMS = {
    384: 0.0015559237217530608,
    768: 0.0006866632029414177,
    640: 0.0007172570913098752,
}
ARMS = ("native", "fused")
FIELDS = ("output", "input", "weight", "bias")
WARMUP, PAIRS = 4, 20


class Capture(NamedTuple):
    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    output: torch.Tensor
    grad: torch.Tensor
    eps: float
    grad_norm: float


def exact(value, expected):
    return (
        value.dtype == expected.dtype
        and value.dtype in (torch.float32, torch.bfloat16)
        and value.device == expected.device
        and torch.equal(value.view(torch.uint8), expected.view(torch.uint8))
    )


def native(x, weight, bias, eps):
    return layer_norm(x, (128,), weight, bias, eps)


def unpack(case):
    """Require the archived shapes and original native forward before timing."""
    if case["label"] != "layer_norm" or case["step"] != 236 or case["amp"] is not False:
        raise ValueError("Unexpected capture identity")
    args = inspect.signature(layer_norm).bind(*case["args"], **case["kwargs"])
    args.apply_defaults()
    x, shape, weight, bias, eps = args.arguments.values()
    grad, output = case["grad"], case["output"]
    if (
        tuple(shape) != (128,)
        or eps != 1e-5
        or x.ndim != 4
        or x.shape[1] not in GRAD_NORMS
        or x.shape != (1, x.shape[1], x.shape[1], 128)
        or grad.shape != x.shape
        or output.shape != x.shape
        or weight.shape != (128,)
        or bias.shape != (128,)
        or x.requires_grad
        or not weight.requires_grad
        or not bias.requires_grad
    ):
        raise ValueError("Unexpected capture arguments")
    for value in (x, weight, bias, grad, output):
        if (
            value.device != x.device
            or value.dtype != torch.float32
            or not value.is_contiguous()
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Invalid captured tensor")
    norm = grad.norm().item()
    if not math.isclose(norm, GRAD_NORMS[x.shape[1]], rel_tol=1e-6):
        raise ValueError("Wrong incoming gradient")
    if not exact(native(x, weight, bias, eps).detach(), output):
        raise ValueError("Native replay differs from capture")
    return Capture(x, weight, bias, output, grad, eps, norm)


def compare(reference, result):
    relative, absolute = {}, {}
    for key, expected, actual in zip(FIELDS, reference, result, strict=True):
        expected, actual = expected.float(), actual.float()
        delta = actual - expected
        relative[key] = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
        absolute[key] = delta.abs().max().item()
        if not math.isfinite(relative[key]) or not math.isfinite(absolute[key]):
            raise ValueError("Nonfinite comparison")
    return relative, absolute


def rng(device):
    state = [random.getstate(), torch.get_rng_state()]
    if device.type == "cuda":
        state.append(torch.cuda.get_rng_state(device))
    return state


def check_state(values, saved, state):
    if not all(exact(x, y) for x, y in zip(values, saved, strict=True)):
        raise ValueError("Modified capture")
    current = rng(values[0].device)
    if current[0] != state[0] or not all(
        torch.equal(x, y) for x, y in zip(current[1:], state[1:], strict=True)
    ):
        raise ValueError("RNG changed")


def timing(events):
    start, middle, end = events
    row = dict(
        forward_ms=start.elapsed_time(middle),
        backward_ms=middle.elapsed_time(end),
        total_ms=start.elapsed_time(end),
    )
    if not all(math.isfinite(t) and t > 0 for t in row.values()):
        raise ValueError("Invalid event timing")
    return row


def run(
    case,
    fused,
    transposed,
    contiguous_grad=False,
    *,
    cast_control=None,
    direct_control=None,
):
    x, weight, bias, output, grad, eps, norm = case
    if cast_control is not None and direct_control is not None:
        raise ValueError("Select exactly one BF16 reference")
    public_bf16 = cast_control is not None or direct_control is not None
    if public_bf16:
        # Public training boundaries seen in the rank-zero layout diagnostic.
        # The captured native output is checked in unpack, before this conversion.
        x, output, grad = (t.bfloat16() for t in (x, output, grad))
    if transposed:
        x, output, grad = (a.transpose(-2, -3) for a in (x, output, grad))
        if contiguous_grad:
            grad = grad.contiguous()
    inputs = (x.detach().requires_grad_(), weight, bias)
    protected = (*inputs, grad, output)
    saved = [v.detach().clone() for v in protected]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    inference = (
        [torch.cuda.Event(enable_timing=True) for _ in range(2)] if public_bf16 else []
    )
    # Force lazy initialization before recording any measurements.
    for event in inference + events:
        event.record()
    events[-1].synchronize()
    state = rng(x.device)
    samples, references = [], {}
    arms = dict(native=native, fused=fused)
    if cast_control is not None:

        def cast(x, weight, bias, eps):
            return cast_control(x.float(), weight, bias, eps).bfloat16()

        arms = dict(cast=cast, direct=fused)
    elif direct_control is not None:
        arms = dict(direct=direct_control, grad=fused)
    names = tuple(arms)
    for i in range(WARMUP + PAIRS):
        sample = dict(first=i % 2)
        for arm in names if i % 2 == 0 else names[::-1]:
            fn = arms[arm]
            if inference:
                with torch.no_grad():
                    inference[0].record()
                    replay = fn(*inputs, eps)
                    inference[1].record()
                inference[1].synchronize()
            events[0].record()
            y = fn(*inputs, eps)
            events[1].record()
            grads = torch.autograd.grad(y, inputs, grad)
            events[2].record()
            events[2].synchronize()
            if i >= WARMUP:
                sample[arm] = timing(events)
                if inference:
                    sample[arm]["no_grad_ms"] = inference[0].elapsed_time(inference[1])

            # A single synchronized triplet can now be reused. Keep the full
            # validations and reference clones outside both event intervals.
            result = (y.detach(), *grads)
            if inference:
                if not (
                    y.is_contiguous()
                    and replay.is_contiguous()
                    and exact(replay, result[0])
                ):
                    raise ValueError(
                        "No-grad and gradient-enabled normalization disagree"
                    )
                del replay
            check_state(protected, saved, state)
            if i == 0:
                for t, target in zip(result, (output, *inputs), strict=True):
                    if (
                        t.shape != target.shape
                        or t.dtype != target.dtype
                        or t.device != target.device
                        or not torch.isfinite(t).all()
                    ):
                        raise ValueError("Invalid output or gradient")
                if arm == "native" and not exact(result[0], output):
                    raise ValueError("Layout replay differs from capture")
                references[arm] = tuple(t.clone() for t in result)
            elif not all(
                exact(t, ref) for t, ref in zip(result, references[arm], strict=True)
            ):
                raise ValueError("Non-repeatable result")
            del y, grads, result
        if i >= WARMUP:
            samples.append(sample)

    control, candidate = names
    relative, absolute = compare(references[control], references[candidate])
    extra = {}
    if inference:
        extra = dict(
            public_bf16=1,
            no_grad_exact=1,
            input_roundtrip=int(exact(case.x, case.x.bfloat16().float())),
            grad_roundtrip=int(exact(case.grad, case.grad.bfloat16().float())),
            bitwise={
                key: int(exact(a, b))
                for key, a, b in zip(
                    FIELDS, references[control], references[candidate], strict=True
                )
            },
        )
        if direct_control is not None:
            if not (
                extra["bitwise"]["output"]
                and extra["input_roundtrip"]
                and extra["grad_roundtrip"]
            ):
                raise ValueError("Unexpected forward or BF16 capture conversion")
            extra["within_tolerance"] = (
                relative["input"] <= 1e-4
                and max(relative["weight"], relative["bias"]) <= 1e-5
            )
    return dict(
        **extra,
        tokens=x.shape[1],
        transposed=int(transposed),
        step=236,
        grad_norm=norm,
        eps=eps,
        amp=0,
        shape=list(x.shape),
        stride=list(x.stride()),
        grad_stride=list(grad.stride()),
        capture_input_grad=int(case.x.requires_grad),
        capture_exact=1,
        inputs_unchanged=1,
        rng_unchanged=1,
        repeat_exact=dict.fromkeys(names, 1),
        relative_l2=relative,
        max_abs=absolute,
        warmup=WARMUP,
        pairs=PAIRS,
        samples=samples,
        medians={
            arm: {k: median(s[arm][k] for s in samples) for k in samples[0][arm]}
            for arm in names
        },
        median_paired_speedup=median(
            s[control]["total_ms"] / s[candidate]["total_ms"] for s in samples
        ),
    )


def main(path, bf16=False):
    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (9, 0) or "H100" not in (
        torch.cuda.get_device_name()
    ):
        raise ValueError("Expected H100")
    torch.set_float32_matmul_precision("high")
    from scripts.openbind.profiling.pair_norm import pair_norm

    case = unpack(torch.load(path, weights_only=True, map_location="cuda:0"))
    op, control = pair_norm, None
    if bf16:
        from scripts.openbind.profiling.pair_norm_bf16 import pair_norm_bf16

        op, control = pair_norm_bf16, pair_norm
    rows = [
        run(case, op, False, cast_control=control),
        run(case, op, True, cast_control=control),
        run(case, op, True, contiguous_grad=True, cast_control=control),
    ]
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 and sys.argv[2:] != ["--bf16"]:
        raise SystemExit("Expected one norm.pt capture and optional --bf16")
    main(sys.argv[1], bf16=len(sys.argv) == 3)
