"""One H100, synthetic BF16 sigmoid gate after a 128×128 projection.

Time forward and backward together, including parameter conversion and
checkpoint replay where applicable. Eager CUDA event times can include idle
intervals. Inspect cubins for both specializations of each projection.
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import output_gate_receipt as receipt
from scripts.openbind.profiling.check_residual_bf16 import same, state

FILES = (
    "hopper_checks.py check_output_gate.py output_gate_receipt.py "
    "output_gate.py gate_bf16.py check_residual_bf16.py"
)
SHAPE = (1, 768, 768, 128)


def require(ok):
    if not ok:
        raise ValueError("Invalid synthetic gate run")


def mismatches(keys, original, trial):
    import torch

    counts = {}
    for k, a, b in zip(keys, original, trial, strict=True):
        require(
            a.shape == b.shape
            and a.dtype == b.dtype
            and a.device == b.device
            and a.stride() == b.stride()
            and torch.isfinite(a).all().item()
            and torch.isfinite(b).all().item()
        )
        dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        counts[k] = int((a.view(dtype) != b.view(dtype)).sum().item())
    return counts


def sweeps(vector, device):
    import torch

    a = (
        torch.arange(-32768, 32768, device=device, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    a = a[torch.isfinite(a)].requires_grad_()
    require(a.numel() == 65280)
    result = {}
    for name, fill in (("unit", torch.ones_like), ("varying", torch.randn_like)):
        o, dy = fill(a).requires_grad_(), fill(a)
        inputs = (a, o, dy)
        saved = tuple(t.detach().clone() for t in inputs)
        before = state(a.is_cuda)
        base = o * a.sigmoid()
        trial = vector(a, o)

        def vjp(y, o=o, dy=dy):
            return y.detach(), *torch.autograd.grad(y, (a, o), dy)

        result[name] = mismatches(("y", "da", "do"), vjp(base), vjp(trial))
        same(saved, inputs)
        same(before, state(a.is_cuda))
    return result


def inspect_kernel(op, kernel):
    from triton.tools.disasm import path_to_cuobjdump

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gate.cubin"
        path.write_bytes(kernel.asm["cubin"])
        sass = subprocess.check_output(
            [path_to_cuobjdump(), "--dump-sass", str(path)], text=True, timeout=30
        )
    return dict(
        **op.metadata(kernel),
        sass_hgmma=sass.count("HGMMA"),
        local_ops=len(re.findall(r"\b(?:STL|LDL)\b", sass)),
    )


def draw(device="cuda", shape=SHAPE):
    import torch

    def operand(grad):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, requires_grad=grad
        )

    w = (
        torch.randn((128, 128), device=device, dtype=torch.float32) / 128**0.5
    ).requires_grad_()
    return operand(True), operand(True), w, operand(False)


def assembly(op):
    import torch

    x, o, w, _ = draw()
    out = torch.empty_like(x)
    gate = torch.empty_like(x)
    tables = {}
    with torch.no_grad():
        cast = w.bfloat16()
        for name in op.CONFIGS:
            tables[name] = {}
            for mode, buffer in (("no_grad", None), ("plain", gate)):
                kernel = op.launch(x, o, cast, out, name, gate=buffer)
                tables[name][mode] = inspect_kernel(op, kernel)
    return tables


def step(fn, mode, data, events=None):
    import torch
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    x, o, w, dy = data
    calls = 0

    def call(x, o, w):
        nonlocal calls
        calls += 1
        return fn(x, o, w)

    if events:
        events[0].record()
    with (
        torch.set_grad_enabled(mode != "no_grad"),
        torch.autocast(x.device.type, dtype=torch.bfloat16),
    ):
        if mode == "checkpoint":
            with set_checkpoint_early_stop(False):
                y = checkpoint(call, x, o, w, use_reentrant=False)
        else:
            y = call(x, o, w)
    if events:
        events[1].record()
    grads = ()
    if mode != "no_grad":
        grads = torch.autograd.grad(y, (x, o, w), dy)
        if events:
            events[2].record()
    require(calls == (2 if mode == "checkpoint" else 1))
    result = (y.detach(), *grads)
    require(
        all(
            t.is_contiguous() and t.shape == ref.shape and t.dtype == ref.dtype
            for t, ref in zip(result, (dy, x, o, w)[: len(result)], strict=True)
        )
    )
    require(
        len({t.untyped_storage().data_ptr() for t in (*data, *result)})
        == len(data) + len(result)
    )
    return result


def operation(op, arm):
    if arm == "native":
        return op.reference
    if arm == "pointwise":
        return op.pointwise
    require(arm in op.CONFIGS)
    return lambda x, o, w: op.project(x, o, w, config=arm)


def measure(op, mode):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    pairs = []
    for i in range(receipt.WARMUP + receipt.PAIRS):
        order = receipt.schedule(i)
        data = draw()
        saved = tuple(t.detach().clone() for t in data)
        before = state(True)
        results, measurements = {}, {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            size = torch.cuda.memory_allocated()
            results[arm] = step(operation(op, arm), mode, data, events)
            start, middle, end = events
            if mode == "no_grad":
                end = middle
            end.synchronize()
            measurements[arm] = dict(
                forward_ms=start.elapsed_time(middle),
                backward_ms=0.0 if end is middle else middle.elapsed_time(end),
                total_ms=start.elapsed_time(end),
                extra_peak_mib=(torch.cuda.max_memory_allocated() - size) / 2**20,
            )
            same(saved, data)
            same(before, state(True))
        for arm in order:
            fields = receipt.FIELDS[:1] if mode == "no_grad" else receipt.FIELDS
            measurements[arm]["mismatches"] = mismatches(
                fields, results["native"], results[arm]
            )
        pairs.append(
            dict(
                order=order,
                warmup=i < receipt.WARMUP,
                measurements=measurements,
                rng_equal=True,
                inputs_unchanged=True,
            )
        )
        del data, saved, results
    return dict(mode=mode, pairs=pairs)


def run():
    import torch

    from scripts.openbind.profiling import output_gate as op

    torch.cuda.set_device(0)
    require(
        torch.__version__ == checks.TORCH
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name(0) == checks.GPU
        and tuple(op.CONFIGS) == receipt.ARMS[2:]
    )
    torch.manual_seed(42)
    sweep = sweeps(op.vector, "cuda")
    cases, kernels, summary = [], {}, None
    if not any(v for counts in sweep.values() for v in counts.values()):
        kernels = assembly(op)
        cases = [measure(op, mode) for mode in receipt.MODES]
        summary = receipt.summarize(cases, kernels)
    result = dict(
        **receipt.metadata(),
        sweeps=sweep,
        kernels=kernels,
        cases=cases,
        summary=summary,
    )
    receipt.validate(result)
    return result


def export(root, job, digest):
    out = root / f"results-{job}"
    require(
        root.resolve() == root
        and out.resolve() == out
        and type(job) is int
        and job > 0
        and re.fullmatch("[a-f0-9]{64}", digest)
    )
    for path in (
        root / "selection",
        root / "id",
        root / "job.log",
        root / "hopper.sha256",
        out / "verified",
        out / "check.log",
    ):
        require(path.is_file() and not path.is_symlink())
    require(
        (root / "id").read_text().strip() == str(job)
        and re.fullmatch(
            r"output-gate 768 worker-(?:[0-9]|10)",
            (root / "selection").read_text().strip(),
        )
    )
    with patch.dict(checks.SOURCES, {"output-gate": FILES}):
        require(checks.manifest(root, "output-gate") == digest)
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*[0-9.]+,\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == checks.GPU and float(info[0][1]) == 700)
    result = json.loads(
        (out / "check.log").read_bytes(), object_pairs_hook=checks.unique
    )
    receipt.validate(result)
    return dict(
        job_id=job,
        manifest_sha256=digest,
        experiment="output-gate",
        crop=768,
        records=[result],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=int)
    parser.add_argument("--manifest")
    args = parser.parse_args()
    require((args.export is None) == (args.manifest is None))
    data = (
        run() if args.export is None else export(Path.cwd(), args.export, args.manifest)
    )
    print(json.dumps(data, allow_nan=False))
