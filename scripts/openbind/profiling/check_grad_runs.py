"""Compare gradient averaging on synthetic, already-summed buffers.

python -m scripts.openbind.profiling.check_grad_runs [--hopper]
The reduction stub passes through tensors. Measurements include the manager's
clone, packing, averaging and copying. They exclude collective latency.
"""

import argparse
import importlib.util
import json
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn

from openfold3.core.utils import grad_manager as stock


def candidate():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "openfold3/core/utils/grad_manager.py"
        path.parent.mkdir(parents=True)
        shutil.copyfile(stock.__file__, path)
        subprocess.run(
            ["git", "apply", Path(__file__).resolve().with_name("grad-runs.patch")],
            cwd=tmp,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("grad_runs", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PerSampleGradManager


def reduce(value, reduce_op):
    if reduce_op != torch.distributed.ReduceOp.SUM:
        raise AssertionError("Unexpected reduction")
    return value


def setup(cls, model):
    manager = cls(gradient_clip_val=1.0)
    manager.setup(model, SimpleNamespace(strategy=SimpleNamespace(reduce=reduce)), None)
    return manager


def assert_same(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError("State keys differ")
        for k in a:
            assert_same(a[k], b[k])
    elif torch.is_tensor(a):
        torch.testing.assert_close(a, b, atol=0, rtol=0, check_stride=True)
    elif a != b:
        raise AssertionError("Non-tensor state differs")


def toy(cls, device):
    # Include stale gradients with no active samples, clipped and unclipped
    # examples, alternating counts, non-contiguous storage and uneven lengths.
    for dtype in (torch.float32, torch.bfloat16):
        for count in (0, 1, 3, 8):

            def trial(implementation, dtype=dtype, count=count):
                torch.manual_seed(42)
                model = nn.ParameterList(
                    [
                        nn.Parameter(torch.randn(7, n, device=device, dtype=dtype).T)
                        for n in (1, 15, 2, 32, 17, 127, 31)
                    ]
                )
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                mgr = setup(implementation, model)
                for step in range(count):
                    for i, p in enumerate(model):
                        p.grad = torch.randn_like(p) * (0.001 if step % 2 else 1)
                        if i == 3 and step % 2 == 0:
                            p.grad = None
                    disabled = {"0", "4"} | ({"1", "2"} if step >= 3 else set())
                    mgr.clip_and_accumulate(disabled_params=disabled)
                for name in ("0", "4"):
                    mgr.grad_accumulator[name].fill_(42)
                mgr.sync_and_average_grads()
                if any(torch.count_nonzero(model[i].grad) for i in (0, 4)):
                    raise AssertionError("Inactive gradient retained")
                grads = {k: p.grad.clone() for k, p in model.named_parameters()}
                optimizer.step()
                mgr.reset_accumulator()
                return dict(
                    gradients=grads,
                    parameters=model.state_dict(),
                    moments=optimizer.state_dict()["state"],
                    accumulator=mgr.grad_accumulator,
                    counts=mgr.parameter_participation_counts,
                )

            assert_same(trial(stock.PerSampleGradManager), trial(cls))
    print(json.dumps(dict(toy_cases=8, optimizer_exact=True)), flush=True)


@torch.no_grad()
def benchmark(cls, *, meta=False):
    from openfold3.entry_points.experiment_runner import skip_random_init
    from openfold3.projects.of3_all_atom.config.model_config import model_config
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom

    with torch.device("meta"), skip_random_init():
        model = OpenFold3(model_config)
    runner = SimpleNamespace(model=model)
    OpenFold3AllAtom._identify_confidence_params(runner)
    names = sorted(k for k, p in model.named_parameters() if p.requires_grad)
    counts = {n: (3 if n in runner.confidence_param_names else 8) for n in names}
    if len(names) != 4147 or set(counts.values()) != {3, 8}:
        raise AssertionError("Check model parameter count and participation")
    if meta:
        print(len(names), len(runner.confidence_param_names))
        return
    model.to_empty(device="cuda")
    arms = dict(stock=setup(stock.PerSampleGradManager, model), runs=setup(cls, model))
    a, b = arms.values()
    if sorted(a.grad_accumulator) != names:
        raise AssertionError("Parameter names changed")
    for name in names:
        a.grad_accumulator[name].normal_()
        b.grad_accumulator[name].copy_(a.grad_accumulator[name])
    for mgr in arms.values():
        mgr.accum_count = 8
        mgr.parameter_participation_counts = counts.copy()
    a.sync_and_average_grads()
    reference = {
        name: p.grad for name, p in model.named_parameters() if p.requires_grad
    }
    b.sync_and_average_grads()
    for name, p in b._params_to_update.items():
        assert_same(reference[name], p.grad)
    del reference
    runs = 1 + sum(counts[x] != counts[y] for x, y in zip(names, names[1:]))
    print(
        json.dumps(
            dict(
                scope="sync_and_average_grads without transport",
                torch=torch.__version__,
                device=torch.cuda.get_device_name(),
                parameters=len(names),
                runs=runs,
                sparse=sum(v == 3 for v in counts.values()),
                exact=True,
            )
        ),
        flush=True,
    )
    rows = []
    for i in range(10):
        times, peaks = {}, {}
        for name in list(arms)[:: 1 if i % 2 == 0 else -1]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            arms[name].sync_and_average_grads()
            torch.cuda.synchronize()
            times[name] = 1000 * (perf_counter() - start)
            peaks[name] = (torch.cuda.max_memory_allocated() - base) / 2**20
        print(
            json.dumps(
                dict(
                    order=list(times), warmup=i < 2, wall_ms=times, extra_peak_mib=peaks
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if i >= 2:
            rows.append(times)
    print(
        json.dumps(
            dict(
                pairs=len(rows),
                median_wall_ms={k: statistics.median(r[k] for r in rows) for k in arms},
                median_saved_ms=statistics.median(r["stock"] - r["runs"] for r in rows),
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hopper", action="store_true")
    mode.add_argument("--meta", action="store_true")
    args = parser.parse_args()
    if args.hopper:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("Use an SM90 GPU")
        torch.cuda.set_device(0)
    torch.set_num_threads(2)
    cls = candidate()
    toy(cls, "cuda" if args.hopper else "cpu")
    if args.hopper or args.meta:
        benchmark(cls, meta=args.meta)


if __name__ == "__main__":
    main()
