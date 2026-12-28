"""Check grad-foreach independently in a stock checkout.

Run python -m scripts.openbind.profiling.check_grad_foreach for the small cases.
Use --meta to inspect the real parameter layout, --full-cpu for full parity or
--hopper for parity and timing on one SM90 GPU. Timing includes clip, accumulation
and reset only. Synthetic inputs, optimizer and distributed work are excluded.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from openfold3.core.utils import grad_manager as stock
from scripts.openbind.profiling.check_grad_runs import assert_same, toy


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def candidate():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "openfold3/core/utils/grad_manager.py"
        path.parent.mkdir(parents=True)
        shutil.copyfile(stock.__file__, path)
        subprocess.run(
            ["git", "apply", Path(__file__).resolve().with_name("grad-foreach.patch")],
            cwd=tmp,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("grad_foreach", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PerSampleGradManager


def build(cls, model, clip, log=False):
    mgr = cls(gradient_clip_val=clip, log_grad_norm=log)
    mgr.setup(model, SimpleNamespace(global_step=201), None)
    return mgr


@torch.no_grad()
def extra_checks(cls, device):
    # Mixed precision uses stock rescaling. Check participation and intermediate
    # state even when every enabled parameter is missing its local gradient.
    for clip in (None, 1.0):
        results = []
        for implementation in (stock.PerSampleGradManager, cls):
            torch.manual_seed(123)
            model = nn.ParameterList(
                nn.Parameter(torch.randn(5, 3, dtype=d, device=device).T)
                for d in (torch.float32, torch.bfloat16, torch.float64)
            )
            mgr = build(implementation, model, clip, log=True)
            rows = []
            for i in range(4):
                for j, p in enumerate(model):
                    p.grad = None if i == 0 or i == j else torch.randn_like(p)
                mgr.clip_and_accumulate(disabled_params={"2"} if i < 3 else None)
                rows.append(
                    dict(
                        grads={
                            k: p.grad.clone() if p.grad is not None else None
                            for k, p in model.named_parameters()
                        },
                        counts=mgr.parameter_participation_counts.copy(),
                        accum={k: g.clone() for k, g in mgr.grad_accumulator.items()},
                        samples=mgr.accum_count,
                    )
                )
            rows.append(
                dict(
                    mean=mgr.avg_unclipped_norm_metric.compute(),
                    maximum=mgr.max_unclipped_norm_metric.compute(),
                )
            )
            mgr.reset_accumulator()
            rows.append(dict(accum=mgr.grad_accumulator, samples=mgr.accum_count))
            results.append(dict(enumerate(rows)))
        assert_same(*results)


def same_tensors(a, b):
    for x, y in zip(a, b, strict=True):
        if (x.dtype, x.shape, x.stride()) != (y.dtype, y.shape, y.stride()):
            raise AssertionError("Gradient layout changed")
        if not torch.equal(
            x.contiguous().reshape(-1).view(torch.uint8),
            y.contiguous().reshape(-1).view(torch.uint8),
        ):
            raise AssertionError("Gradient or accumulator bytes changed")


@torch.no_grad()
def full(cls, device, meta):
    from openfold3.entry_points.experiment_runner import skip_random_init
    from openfold3.projects.of3_all_atom.config.model_config import model_config
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom

    with torch.device("meta"), skip_random_init():
        model = OpenFold3(model_config)
    runner = SimpleNamespace(model=model)
    OpenFold3AllAtom._identify_confidence_params(runner)
    confidence = runner.confidence_param_names
    count = sum(p.requires_grad for p in model.parameters())
    elements = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (count, elements, len(confidence)) != (4147, 368293788, 243):
        raise AssertionError("Unexpected OF3 parameter layout")
    layout = dict(parameters=count, elements=elements, sparse=len(confidence))
    if meta:
        emit(**layout)
        return

    gpu = device == "cuda"
    model.to_empty(device=device)
    clip = model_config.settings.gradient_clipping.clip_val
    arms = {
        "stock": build(stock.PerSampleGradManager, model, clip),
        "foreach": build(cls, model, clip),
    }
    params = list(arms["stock"]._params_to_update.values())
    original = [torch.randn_like(p) for p in params]
    torch._foreach_mul_(original, 2 * clip / elements**0.5)
    work = [torch.empty_like(g) for g in original]
    for p, g in zip(params, work, strict=True):
        p.grad = g

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16) if gpu else nullcontext()

    # Stock and candidate share the same parameters. Restore the same input
    # before each call and compare the in-place outputs before reset.
    for disabled in (set(), confidence):
        norms = []
        for name, mgr in arms.items():
            torch._foreach_copy_(work, original)
            with (
                patch.object(
                    mgr, "log_outlier_samples", wraps=mgr.log_outlier_samples
                ) as log,
                amp(),
            ):
                mgr.clip_and_accumulate(logging_info={}, disabled_params=disabled)
            norms.append(log.call_args.kwargs["global_norm"])
            if mgr.accum_count != 1 or mgr.parameter_participation_counts != {
                k: 1 for k in mgr._params_to_update if k not in disabled
            }:
                raise AssertionError("Incorrect sample participation")
            if name == "stock":
                clipped = [p.grad.clone() for p in params]
            else:
                same_tensors(clipped, (p.grad for p in params))
                del clipped
        if norms[0] != norms[1] or not norms[0] > clip:
            raise AssertionError("Expected identical active clipping norms")
        same_tensors(*(m.grad_accumulator.values() for m in arms.values()))
        for mgr in arms.values():
            mgr.reset_accumulator()
            if mgr.accum_count or mgr.parameter_participation_counts:
                raise AssertionError("Counts retained after reset")
        same_tensors(*(m.grad_accumulator.values() for m in arms.values()))

    emit(
        scope="clip_and_accumulate plus reset_accumulator",
        **layout,
        torch=torch.__version__,
        device=torch.cuda.get_device_name() if gpu else "cpu",
        clip=clip,
        exact=True,
    )
    if not gpu:
        return
    rows = []
    # Counterbalance both arm orders for full and skipped confidence updates.
    for i in range(10):
        disabled = confidence if (i // 2) % 2 else set()
        wall, peak = {}, {}
        for name in list(arms)[:: 1 if i % 2 == 0 else -1]:
            mgr = arms[name]
            torch._foreach_copy_(work, original)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            with amp():
                start = perf_counter()
                mgr.clip_and_accumulate(logging_info={}, disabled_params=disabled)
                mgr.reset_accumulator()
                torch.cuda.synchronize()
                wall[name] = (perf_counter() - start) * 1000
            peak[name] = (torch.cuda.max_memory_allocated() - base) / 2**20
        emit(
            order=list(wall),
            disabled=len(disabled),
            warmup=i < 2,
            wall_ms=wall,
            extra_peak_mib=peak,
        )
        if i >= 2:
            rows.append(wall)
    emit(
        pairs=len(rows),
        median_wall_ms={k: median(r[k] for r in rows) for k in arms},
        median_saved_ms=median(r["stock"] - r["foreach"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hopper", action="store_true")
    mode.add_argument("--meta", action="store_true")
    mode.add_argument("--full-cpu", action="store_true")
    args = parser.parse_args()
    device = "cpu"
    if args.hopper:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("Use an SM90 GPU")
        torch.cuda.set_device(0)
        device = "cuda"
    torch.set_num_threads(2)
    cls = candidate()
    extra_checks(cls, device)
    toy(cls, device)
    if args.hopper or args.meta or args.full_cpu:
        full(cls, device, args.meta)


if __name__ == "__main__":
    main()
