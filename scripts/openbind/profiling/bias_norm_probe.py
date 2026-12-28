"""Screen the dense attention-bias LayerNorm shape on a single H100.

Job 9265's pair capture is a proxy for the 48 trunk sites. Each arm gets a
fresh forward and its own autograd statistics. The projection uses no-grad
timings for forward-only visits and excludes overlap and other training work.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import hopper_checks as checks

require = checks.require
CAPTURE = 8181
N, GRAD_NORM, DIGEST = checks.NORM_CAPTURES[CAPTURE]
WARMUP, PAIRS = 4, 20
ARMS = ("stock", "grad")
TIMES = ("no_grad_ms", "forward_ms", "backward_ms", "total_ms")
LIMITS = dict(output=1e-4, input=1e-4, weight=1e-5, bias=1e-5)
SITES, RECYCLES, UPDATES = 48, 254, 180
MIN_MS = 100.0


def summary(samples, errors):
    def delta(sample, field):
        return sample["stock"][field] - sample["grad"][field]

    forward_only = SITES * (1 + RECYCLES / UPDATES)
    projected = [
        forward_only * delta(sample, "no_grad_ms") + SITES * delta(sample, "total_ms")
        for sample in samples
    ]
    passed = all(errors[k] <= limit for k, limit in LIMITS.items())
    saving = median(projected)
    return dict(
        medians={
            arm: {key: median(s[arm][key] for s in samples) for key in TIMES}
            for arm in ARMS
        },
        median_paired_saved_ms={
            key: median(delta(s, key) for s in samples) for key in TIMES
        },
        median_paired_speedup=median(
            s["stock"]["total_ms"] / s["grad"]["total_ms"] for s in samples
        ),
        forward_only_per_update=forward_only,
        forward_backward_per_update=SITES,
        projected_saved_ms_per_update=saving,
        projected_wins=sum(v > 0 for v in projected),
        min_saved_ms_per_update=MIN_MS,
        within_tolerance=passed,
        cost_passed=saving >= MIN_MS,
        screen_passed=passed and saving >= MIN_MS,
    )


def validate(row):
    """Recompute the paired screen and preserve finite negative results."""
    metric = dict.fromkeys(TIMES, checks.positive)
    errors = dict.fromkeys(LIMITS, lambda v: checks.finite(v) and v >= 0)
    stride = [N * N * 128, N * 128, 128, 1]
    counts = {k: stride[0] if k in ("input", "output") else 128 for k in LIMITS}
    rules = dict(
        tokens=N,
        step=236,
        grad_norm=lambda v: (
            checks.positive(v) and math.isclose(v, GRAD_NORM, rel_tol=1e-6)
        ),
        eps=1e-5,
        gpu=checks.GPU,
        torch=checks.TORCH,
        amp=0,
        transposed=0,
        shape=[1, N, N, 128],
        stride=stride,
        grad_stride=stride,
        public_bf16=1,
        capture_input_grad=0,
        capture_exact=1,
        input_roundtrip=1,
        grad_roundtrip=1,
        inputs_unchanged=1,
        rng_unchanged=1,
        no_alias=1,
        no_grad_exact=1,
        repeat_exact=dict.fromkeys(ARMS, 1),
        relative_l2=errors,
        max_abs=errors,
        elements=counts,
        mismatched_elements=dict.fromkeys(LIMITS, lambda v: type(v) is int and v >= 0),
        bitwise=dict.fromkeys(LIMITS, lambda v: type(v) is int and v in (0, 1)),
        warmup=WARMUP,
        pairs=PAIRS,
        samples=[
            dict(first=i % 2, **dict.fromkeys(ARMS, metric)) for i in range(PAIRS)
        ],
    )
    require(type(row) is dict and rules.keys() <= row.keys())
    checks.expect({k: row[k] for k in rules}, rules)
    for field, count in counts.items():
        mismatch = row["mismatched_elements"][field]
        require(mismatch <= count and row["bitwise"][field] == int(mismatch == 0))
        if not mismatch:
            require(row["relative_l2"][field] == row["max_abs"][field] == 0)
    for sample in row["samples"]:
        for arm in ARMS:
            t = sample[arm]
            require(
                math.isclose(
                    t["forward_ms"] + t["backward_ms"],
                    t["total_ms"],
                    rel_tol=1e-5,
                    abs_tol=1e-5,
                )
            )
    derived = summary(row["samples"], row["relative_l2"])
    checks.expect({k: v for k, v in row.items() if k not in rules}, derived)
    return row


def stock(x, weight, bias, eps):
    import torch

    with torch.amp.autocast(x.device.type, enabled=False):
        return torch.nn.functional.layer_norm(
            x.float(), (128,), weight.float(), bias.float(), eps
        ).bfloat16()


def trial(fn, inputs, dy, eps, events):
    import torch

    from scripts.openbind.profiling import check_pair_norm as replay

    begin, end, start, middle, stop = events
    with torch.no_grad():
        begin.record()
        plain = fn(*inputs, eps)
        end.record()
    end.synchronize()
    start.record()
    y = fn(*inputs, eps)
    middle.record()
    grads = torch.autograd.grad(y, inputs, dy)
    stop.record()
    stop.synchronize()
    times = replay.timing((start, middle, stop))
    times["no_grad_ms"] = begin.elapsed_time(end)

    # Keep every tensor live until all storage identities have been checked.
    live = (*inputs, dy, plain, y, *grads)
    require(len({v.untyped_storage().data_ptr() for v in live}) == len(live))
    result = (y.detach(), *grads)
    for value, target in zip((plain, *result), (dy, dy, *inputs), strict=True):
        require(
            value.shape == target.shape
            and value.dtype == target.dtype
            and value.device == target.device
            and value.is_contiguous()
            and not value.requires_grad
        )
    require(replay.exact(plain, result[0]))
    return result, times


def measure(case, candidate):
    import torch

    from scripts.openbind.profiling import check_pair_norm as replay

    require(case.x.shape == (1, N, N, 128) and torch.is_grad_enabled())
    x, dy = case.x.bfloat16(), case.grad.bfloat16()
    require(replay.exact(case.x, x.float()) and replay.exact(case.grad, dy.float()))
    inputs = (x.detach().requires_grad_(), case.weight, case.bias)
    protected = (*inputs, dy)
    versions = [v._version for v in protected]
    saved = [v.detach().clone() for v in protected]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for event in events:
        event.record()
    events[-1].synchronize()
    state = replay.rng(x.device)
    functions = dict(stock=stock, grad=candidate)
    samples, references = [], {}
    for i in range(WARMUP + PAIRS):
        sample = dict(first=i % 2)
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            result, sample[arm] = trial(functions[arm], inputs, dy, case.eps, events)
            require(versions == [v._version for v in protected])
            replay.check_state(protected, saved, state)
            if i == 0:
                require(all(torch.isfinite(t).all() for t in result))
                if arm == "stock":
                    require(replay.exact(result[0], case.output.bfloat16()))
                references[arm] = tuple(t.clone() for t in result)
            else:
                require(
                    all(
                        replay.exact(a, b)
                        for a, b in zip(result, references[arm], strict=True)
                    )
                )
            del result
        if i >= WARMUP:
            samples.append(sample)

    control, fused = (references[k] for k in ARMS)
    relative, absolute = replay.compare(control, fused)
    elements, differences = {}, {}
    for key, a, b in zip(LIMITS, control, fused, strict=True):
        dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        elements[key] = a.numel()
        differences[key] = torch.count_nonzero(a.view(dtype) != b.view(dtype)).item()
    return dict(
        tokens=x.shape[1],
        step=236,
        grad_norm=case.grad_norm,
        eps=case.eps,
        amp=0,
        transposed=0,
        shape=list(x.shape),
        stride=list(x.stride()),
        grad_stride=list(dy.stride()),
        public_bf16=1,
        capture_input_grad=int(case.x.requires_grad),
        capture_exact=1,
        input_roundtrip=1,
        grad_roundtrip=1,
        inputs_unchanged=1,
        rng_unchanged=1,
        no_alias=1,
        no_grad_exact=1,
        repeat_exact=dict.fromkeys(ARMS, 1),
        relative_l2=relative,
        max_abs=absolute,
        elements=elements,
        mismatched_elements=differences,
        bitwise={k: int(v == 0) for k, v in differences.items()},
        warmup=WARMUP,
        pairs=PAIRS,
        samples=samples,
        **summary(samples, relative),
    )


def main(path):
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind.profiling.check_pair_norm import unpack
    from scripts.openbind.profiling.pair_norm_grad import pair_norm_grad

    _configure_torch_backend()
    require(torch.cuda.device_count() == 1)
    torch.cuda.set_device(0)
    require(torch.cuda.get_device_capability() == (9, 0))
    gpu, version = torch.cuda.get_device_name(), str(torch.__version__)
    require(gpu == checks.GPU and version == checks.TORCH)
    torch.set_float32_matmul_precision("high")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == DIGEST)
        stream.seek(0)
        case = unpack(torch.load(stream, weights_only=True, map_location="cuda:0"))
    row = dict(gpu=gpu, torch=version, **measure(case, pair_norm_grad))
    print(json.dumps(validate(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Expected the verified dense 8181 norm.pt")
    main(Path(sys.argv[1]))
