"""Synthetic post-clip H100 comparison on the actual OF3 parameter layout.

Invoke with torch.distributed.run on the validated campaign source. No
weights or training data are loaded. Timings include creating gradients,
count handling, packing, reduction and unflattening. No optimizer step.
"""

import json
import math
import os
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

ARMS = ("incumbent", "flat", "buckets")
DESIGN = tuple(permutations(ARMS))
ORDERS = (ARMS, ARMS[::-1], *DESIGN, *reversed(DESIGN), *DESIGN, *reversed(DESIGN))
SIZES = {"flat": 2**31, "buckets": 128 * 2**20}
TASKS = ("dense", "sparse")


def require(ok):
    if not ok:
        raise ValueError("Invalid post-clip comparison")


def summarize(rows):
    require(len(rows) == len(ORDERS))
    samples = {k: [] for k in ARMS}
    for i, (order, row) in enumerate(zip(ORDERS, rows, strict=True)):
        require(row["order"] == list(order))
        for k in ARMS:
            values = row[k]
            require(
                len(values) == 3
                and min(values[:2]) > 0
                and all(math.isfinite(v) and v >= 0 for v in values)
            )
            if i >= 2:
                samples[k].append(values)
    results = {}
    for k, s in samples.items():
        savings = [a[0] - b[0] for a, b in zip(samples[ARMS[0]], s, strict=True)]
        results[k] = dict(
            max_rank_ms=median(x[0] for x in s),
            max_stream_ms=median(x[1] for x in s),
            max_extra_mib=max(x[2] for x in s),
            median_saved_ms=median(savings),
            faster_pairs=sum(t > 0 for t in savings),
        )
    return results


def validate(result):
    require(result["placement"] in ([1, 8], [2, 4], [2, 8]))
    require(
        result["parameters"] == 4147
        and result["elements"] == 368293788
        and result["sparse_parameters"] == 243
    )
    require(result["buckets"]["flat"] == 1 and result["buckets"]["buckets"] >= 11)
    for case in TASKS:
        block = result[case]
        require(block["summary"] == summarize(block["samples"]))
        for name in SIZES:
            drift = block["parity"][name]
            require(len(drift) == 3 and all(math.isfinite(x) and x >= 0 for x in drift))
            require(
                drift[0] <= result["elements"] and drift[1] < 1e-5 and drift[2] < 1e-5
            )
    return result


def run():
    import torch
    import torch.distributed as dist
    from flat_postclip import FlatPostclip

    from openfold3.core.utils.grad_manager import PerSampleGradManager
    from openfold3.entry_points.experiment_runner import skip_random_init
    from openfold3.projects.of3_all_atom.config.model_config import model_config
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom

    class Strategy:
        @staticmethod
        def reduce(tensor, reduce_op):
            dist.all_reduce(tensor, op=reduce_op)
            return tensor

    rank, local, world = [
        int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    ]
    per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    torch.cuda.set_device(local)
    require(
        torch.cuda.device_count() == per_node and "H100" in torch.cuda.get_device_name()
    )
    torch.manual_seed(4167 + rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        with torch.device("meta"), skip_random_init():
            model = OpenFold3(model_config)
        runner = SimpleNamespace(model=model)
        OpenFold3AllAtom._identify_confidence_params(runner)
        confidence = runner.confidence_param_names
        model.to_empty(device="cuda")
        mgr = PerSampleGradManager(gradient_clip_val=10.0)
        mgr.setup(
            model,
            SimpleNamespace(global_rank=rank, global_step=201, strategy=Strategy()),
            None,
        )
        pools = {
            k: FlatPostclip(mgr, dist.group.WORLD, max_bytes=size)
            for k, size in SIZES.items()
        }
        arms = dict(
            incumbent=mgr.sync_and_average_grads,
            **{k: m.sync for k, m in pools.items()},
        )
        params = pools["flat"].params
        count = sum(p.numel() for p in params)
        require((len(params), count, len(confidence)) == (4147, 368293788, 243))
        require(set(confidence) <= set(mgr._params_to_update))
        meta = dict(
            parameters=len(params),
            elements=count,
            sparse_parameters=len(confidence),
            placement=[world // per_node, per_node],
            buckets={k: len(p.buckets) for k, p in pools.items()},
        )

        def clear():
            model.zero_grad(set_to_none=True)

        def flat():
            return torch.cat([p.grad.reshape(-1) for p in params])

        def screen():
            clear()
            arms["incumbent"]()
            ref = flat()
            require(torch.isfinite(ref).all().item() and ref.norm().item() > 0)
            parity = {}
            for k in SIZES:
                clear()
                arms[k]()
                g = flat()
                diff = ref - g
                v = torch.stack(
                    (
                        (ref.view(torch.int32) != g.view(torch.int32))
                        .long()
                        .sum()
                        .double(),
                        diff.abs().max().double(),
                        (diff.norm() / ref.norm()).double(),
                    )
                )
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
                parity[k] = v.tolist()
                del g, diff
            clear()
            return parity

        def time_pass(k):
            clear()
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            t0 = perf_counter_ns()
            start.record()
            arms[k]()
            end.record()
            torch.cuda.synchronize()
            dt = (perf_counter_ns() - t0) / 1e6
            increment = (torch.cuda.max_memory_allocated() - baseline) / 2**20
            v = torch.tensor(
                [dt, start.elapsed_time(end), increment],
                device="cuda",
                dtype=torch.float64,
            )
            dist.all_reduce(v, op=dist.ReduceOp.MAX)
            return v.tolist()

        with torch.no_grad():
            for task in TASKS:
                # Synthetic accumulator values after clipping. Explicit
                # participation emulates three active ranks on a sparse head.
                mgr.accum_count = 1
                for name, t in mgr.grad_accumulator.items():
                    active = task == "dense" or rank < 3 or name not in confidence
                    mgr.parameter_participation_counts[name] = int(active)
                    if active:
                        t.normal_(std=0.0001)
                    else:
                        t.zero_()
                parity = screen()
                rows = [
                    dict(order=list(order), **{k: time_pass(k) for k in order})
                    for order in ORDERS
                ]
                meta[task] = dict(parity=parity, samples=rows, summary=summarize(rows))
                clear()
                mgr.reset_accumulator()
        validate(meta)
        if rank == 0:
            with Path("metrics.json").open("x") as f:
                json.dump(meta, f, allow_nan=False)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
