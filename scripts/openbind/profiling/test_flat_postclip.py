"""Compare the incumbent and persistent buckets over a real two-rank Gloo group."""

import importlib.util
import runpy
import shutil
import subprocess
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace


class Strategy:
    @staticmethod
    def reduce(tensor, reduce_op):
        import torch.distributed as dist

        dist.all_reduce(tensor, op=reduce_op)
        return tensor


def run_rank(rank, url):
    import torch
    import torch.distributed as dist

    from openfold3.core.utils.exponential_moving_average import ExponentialMovingAverage
    from scripts.openbind.profiling import rerun
    from scripts.openbind.profiling.flat_postclip import FlatPostclip

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, world_size=2, rank=rank, timeout=timedelta(seconds=60)
    )
    try:
        with tempfile.TemporaryDirectory() as directory:
            relative = rerun.EXPERIMENTS["grad-foreach"]
            target = Path(directory) / relative
            target.parent.mkdir(parents=True)
            shutil.copyfile(rerun.ROOT / relative, target)
            for layer in ("grad-foreach", "grad-runs", "grad-disabled"):
                if layer == "grad-disabled":
                    if rerun.sha(target) != rerun.STACK_LOOP_CHANGES[relative][1]:
                        raise ValueError("Different incumbent manager")
                    original = runpy.run_path(str(target))["PerSampleGradManager"]
                subprocess.run(
                    ["git", "apply", str(rerun.HERE / (layer + ".patch"))],
                    cwd=directory,
                    check=True,
                )
            guarded = runpy.run_path(str(target))["PerSampleGradManager"]

        def run(cap):
            model = torch.nn.ParameterDict(
                {
                    k: torch.nn.Parameter(torch.full(shape, 0.5))
                    for k, shape in (
                        ("head", (2, 3)),
                        ("missing", (2,)),
                        ("disabled", (1,)),
                        ("body", (4,)),
                        ("aux", (2, 2)),
                        ("bias", (1,)),
                    )
                }
            )
            trainer = SimpleNamespace(
                global_rank=rank, global_step=200, strategy=Strategy()
            )
            mgr = (guarded if cap else original)(
                gradient_clip_val=10.0, accumulate_grad_batches=3
            )
            mgr.setup(model, trainer, None)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            ema = ExponentialMovingAverage(model, decay=0.97)
            ema.init_params(model)
            pool = FlatPostclip(mgr, dist.group.WORLD, max_bytes=cap) if cap else None
            receipts = []

            def save(t):
                receipts.append(
                    t.detach().reshape(-1).contiguous().view(torch.uint8).tolist()
                )

            for step in range(4):
                for micro in range(3):
                    opt.zero_grad(set_to_none=True)
                    for j, (name, p) in enumerate(model.items()):
                        if name == "missing" or (name == "aux" and rank == 0):
                            continue
                        v = (
                            (j + 1)
                            * (rank + 1)
                            * (micro + 1)
                            * (-1 if step == 2 else 1)
                        )
                        p.grad = torch.full_like(p, v * (0.0125 if micro == 0 else 1.0))
                    disabled = {"disabled"}
                    if micro != rank:
                        disabled.add("head")
                    if step == 3:
                        # The ungated manager requires a nonempty enabled list.
                        # Leaving a missing gradient enabled gives the same zero counts.
                        disabled = set(model.keys())
                        if not cap:
                            disabled.remove("missing")
                    mgr.clip_and_accumulate(disabled_params=disabled)
                if pool:
                    pool.sync()
                else:
                    mgr.sync_and_average_grads()
                for name, p in model.items():
                    save(p.grad)
                    if name in ("disabled", "missing") and torch.count_nonzero(p.grad):
                        raise AssertionError("Inactive parameter was updated")
                opt.step()
                ema.update(model)
                for name, p in model.items():
                    save(p)
                    save(ema.params[name])
                    for k in ("step", "exp_avg", "exp_avg_sq"):
                        save(opt.state[p][k])
                mgr.reset_accumulator()
                if mgr.accum_count or mgr.parameter_participation_counts:
                    raise AssertionError("Stale participation")
            # Even a global zero-sample call must clear stale optimizer inputs.
            if pool:
                pool.sync()
            else:
                mgr.sync_and_average_grads()
            for p in model.parameters():
                save(p.grad)
            return receipts

        expected = run(None)
        for cap in (2**31, 20):
            if run(cap) != expected:
                raise AssertionError(f"State drift on rank {rank}, bucket size {cap}")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name)
        for name in ("torch", "pytorch_lightning", "torchmetrics")
    ),
    "Requires the training Python packages",
)
class Flat(unittest.TestCase):
    def test_postclip(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as d:
            url = (Path(d) / "group").as_uri()
            mp.spawn(run_rank, args=(url,), nprocs=2, join=True)

    def test_unsupported_layout(self):
        import torch

        from scripts.openbind.profiling.flat_postclip import buckets

        for t in (
            torch.empty(0),
            torch.ones(2, 3).T,
            torch.ones(1, dtype=torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                list(buckets([t], 32))
