"""Check the EMA patch in a stock OF3 checkout without changing its source.

Run `python -m scripts.openbind.profiling.check_ema` for the CPU parity checks.
Add --hopper for matched timing with synthetic weights and the actual OF3
state dictionary on one Hopper GPU. --full-cpu exercises that fixture locally.
Elapsed times cover EMA.update including state-dict traversal and device sync.
"""

import argparse
import importlib.util
import inspect
import json
import shutil
import statistics
import subprocess
import tempfile
import warnings
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

from openfold3.core.utils.exponential_moving_average import (
    ExponentialMovingAverage as Stock,
)


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def load_candidate():
    here = Path(__file__).resolve()
    source = Path("openfold3/core/utils/exponential_moving_average.py")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / source
        target.parent.mkdir(parents=True)
        shutil.copyfile(inspect.getfile(Stock), target)
        subprocess.run(
            ["git", "apply", here.with_name("ema-foreach.patch")], cwd=tmp, check=True
        )
        spec = importlib.util.spec_from_file_location("ema_foreach", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ExponentialMovingAverage


def identical(a, b):
    """Strict equality, including mixed dtypes, signed zero and stored buffers."""
    if isinstance(a, dict):
        if tuple(a) != tuple(b):
            raise AssertionError("Different keys or ordering")
        for key in a:
            identical(a[key], b[key])
    elif torch.is_tensor(a):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            raise AssertionError("Different tensor metadata")
        x, y = (t.contiguous().reshape(-1).view(torch.uint8) for t in (a, b))
        if not torch.equal(x, y):
            raise AssertionError("EMA values differ")
    elif a != b:
        raise AssertionError("EMA state differs")


def dispatch(ema, model):
    """Validate the actual chunk sizes outside timed regions."""
    calls = []
    original = torch._foreach_sub

    def check(targets, sources):
        size = sum(t.nbytes for t in targets)
        if len(targets) > 128 or (len(targets) > 1 and size > 32 * 1024**2):
            raise AssertionError("Oversized EMA chunk")
        calls.append((len(targets), size))
        return original(targets, sources)

    with patch.object(torch, "_foreach_sub", new=check):
        ema.update(model)
    return calls


@torch.no_grad()
def checks(candidate, device):
    model = nn.Module()
    model.left = nn.Sequential(nn.Linear(7, 5), nn.Linear(5, 4))
    model.leftover = nn.Linear(4, 3)
    model.shared = model.left[0]
    model.many = nn.ParameterList([nn.Parameter(torch.randn(7)) for _ in range(131)])
    model.register_buffer("version_tensor", torch.tensor([2.0, 0.0, 0.0]))
    model.register_buffer("scalar", torch.tensor(0.5))
    model.register_buffer("empty", torch.empty(0))
    model.register_buffer("fp16_buffer", torch.randn(13, dtype=torch.float16))
    model.register_buffer("bf", torch.randn(15, dtype=torch.bfloat16))
    model.register_buffer("fp64_buffer", torch.randn(21, dtype=torch.float64))
    model.register_buffer("transposed", torch.randn(3, 5).T)
    model.to(device)
    for selected in (None, ["left"], ["left.0.bias", "shared.weight"], ["missing"]):
        ref = Stock(model, 0.999, selected)
        new = candidate(model, 0.999, selected)
        ref.init_params(model)
        new.init_params(model)
        original = {k: t.clone() for k, t in new.params.items()}
        for t in (*model.parameters(), *model.buffers()):
            t.normal_()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ref.update(model)
            calls = dispatch(new, model)
        if selected == ["missing"]:
            if len(caught) != 2 or calls:
                raise AssertionError("Empty selection did not preserve the warning")
        elif not calls or (selected is None and max(n for n, _ in calls) != 128):
            raise AssertionError("Expected chunked foreach dispatch")
        identical(ref.state_dict(), new.state_dict())
        for k, t in new.params.items():
            if selected is not None and not any(
                k == p or k.startswith(p + ".") for p in selected
            ):
                identical(original[k], t)
        # Restore the candidate from stock, and stock from candidate. Check
        # the next update after moving the EMA tensors and changing weights.
        a, b = Stock(model, 0.5, selected), candidate(model, 0.5, selected)
        a.load_state_dict(new.state_dict())
        b.load_state_dict(ref.state_dict())
        a.to(device)
        b.to(device)
        before = {k: t.clone() for k, t in new.params.items()}
        for t in model.parameters():
            t.uniform_(-1, 1)
        if selected != ["missing"]:
            a.update(model)
            b.update(model)
        identical(a.state_dict(), b.state_dict())
        identical(before, new.params)
        identical(before, ref.params)
    # Nested custom mappings and mixed storage dtype follow the stock path.
    left = {
        "inner": {
            "x": torch.randn(5, device=device),
            "y": torch.randn(9, dtype=torch.float64, device=device),
        }
    }
    right = {"inner": {k: t.clone() for k, t in left["inner"].items()}}
    source = {
        "inner": {
            k: torch.randn_like(t, dtype=torch.float32)
            for k, t in left["inner"].items()
        }
    }
    a._update_state_dict_(source, left)
    b._update_state_dict_(source, right)
    identical(left, right)
    # Stock rejects averaging integer buffers with a floating-point decay.
    # Preserve that error instead of silently dropping or retyping them.
    for ema in (a, b):
        try:
            ema._update_state_dict_(
                {"i": torch.ones(1, dtype=torch.long, device=device)},
                {"i": torch.zeros(1, dtype=torch.long, device=device)},
            )
        except RuntimeError:
            continue
        raise AssertionError("Unexpected integer-buffer behavior")
    emit(
        scope="EMA parity",
        device=device,
        exact=True,
        mixed_buffers=True,
        subsets=True,
        restoration=True,
    )


@torch.no_grad()
def full(candidate, device, pairs):
    from openfold3.entry_points.experiment_runner import skip_random_init
    from openfold3.projects.of3_all_atom.config.model_config import model_config
    from openfold3.projects.of3_all_atom.model import OpenFold3

    cuda = device == "cuda"
    # Every weight is replaced below. Avoid sampling SciPy arrays for meta.
    with torch.device("meta"), skip_random_init():
        model = OpenFold3(model_config)
    model.to_empty(device=device)
    tensors = (*model.parameters(), *model.buffers())
    states = model.state_dict()
    if len(states) != 4890 or len(list(model.parameters())) != 4147:
        raise AssertionError("Unexpected OF3 state layout")
    for t in tensors:
        t.normal_(std=0.03)
    arms = {"stock": Stock(model, 0.999), "foreach": candidate(model, 0.999)}
    for ema in arms.values():
        ema.init_params(model)
    for t in tensors:
        t.normal_(std=0.03)
    arms["stock"].update(model)
    calls = dispatch(arms["foreach"], model)
    if sum(n for n, _ in calls) != len(states):
        raise AssertionError("Incomplete full-model foreach dispatch")
    identical(arms["stock"].state_dict(), arms["foreach"].state_dict())
    emit(
        scope="synthetic OpenFold3 EMA.update",
        state_fields=len(states),
        parameters=len(list(model.parameters())),
        state_bytes=sum(t.nbytes for t in states.values()),
        chunks=len(calls),
        max_chunk_bytes=max(b for _, b in calls),
        device=torch.cuda.get_device_name() if cuda else "cpu",
        torch=torch.__version__,
    )
    samples = []
    for i in range(2 + pairs):
        order = ("stock", "foreach") if i % 2 == 0 else ("foreach", "stock")
        elapsed, peak = {}, {}
        for t in tensors:
            t.normal_(std=0.03)
        for arm in order:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            start = perf_counter()
            arms[arm].update(model)
            if cuda:
                torch.cuda.synchronize()
            elapsed[arm] = (perf_counter() - start) * 1000
            if cuda:
                peak[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
        identical(arms["stock"].state_dict(), arms["foreach"].state_dict())
        row = dict(
            order=order,
            warmup=i < 2,
            wall_ms=elapsed,
            extra_peak_mib=peak,
            exact=True,
            speedup=elapsed["stock"] / elapsed["foreach"],
        )
        emit(**row)
        if i >= 2:
            samples.append(row)
    emit(
        pairs=pairs,
        median_wall_ms={
            k: statistics.median(row["wall_ms"][k] for row in samples) for k in arms
        },
        median_paired_speedup=statistics.median(row["speedup"] for row in samples),
        exact=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--hopper", action="store_true")
    target.add_argument("--full-cpu", action="store_true")
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Use a positive number of pairs")
    if args.hopper:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("Use an SM90 GPU for --hopper")
        torch.cuda.set_device(0)
    device = "cuda" if args.hopper else "cpu"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    candidate = load_candidate()
    checks(candidate, device)
    if args.hopper or args.full_cpu:
        full(candidate, device, args.pairs)


if __name__ == "__main__":
    main()
