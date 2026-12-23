"""Launch the original rank with optional diagnostic ranges. One worker per rank."""

import json
import os
import sys
from contextlib import suppress
from functools import wraps
from pathlib import Path
from time import monotonic_ns, process_time_ns

import torch

out = Path(os.environ["OUT"])
rank = int(os.environ["SLURM_PROCID"])
mode = os.environ["MODE"]
detail = rank == int(os.getenv("DETAIL_RANK", "0"))
lo, hi = int(os.getenv("FIRST", "232")), int(os.getenv("LAST", "238"))
step = 201
cycle = -1
backward = False
events = []
capture = None


class PrefixComplete(Exception):
    pass


worker = __name__ == "__mp_main__"


def flush():
    with (out / ("loader.jsonl" if worker else "trainer.jsonl")).open("a") as f:
        for row in events:
            f.write(json.dumps(row) + "\n")
    events.clear()


def instrument(obj, name, phase=None, deep=False):
    original = getattr(obj, name)
    label = phase or name

    @wraps(original)
    def call(*args, **kwargs):
        global step, cycle, backward
        if (
            mode == "perf"
            and detail
            and worker
            and label == "fetch_with_collate"
            and step == lo
        ):
            import host_perf

            host_perf.start(out, "worker")
        entered = step
        selected = lo <= step <= hi
        if deep and not (selected and detail):
            return original(*args, **kwargs)
        if label == "template":
            cycle += 1
        if label == "backward":
            backward = True
        direction = (
            "recompute"
            if backward and label != "backward"
            else "backward"
            if backward
            else "grad"
            if torch.is_grad_enabled()
            else "no_grad"
        )
        mark = selected and not worker and mode != "host"
        if mark:
            tag = f"u{step}/r{rank}/c{cycle}/{direction}/{label}"
            if capture is not None:
                capture.push(tag)
            torch.cuda.nvtx.range_push(tag)
            scope = torch.profiler.record_function(tag)
            scope.__enter__()
        probe = mode == "host" and label in (
            "create_all_features",
            "wait",
            "backward",
            "_sync_and_average_grads",
        )

        def proc():
            return [
                Path("/proc/self/" + k).read_text() for k in ("io", "schedstat", "stat")
            ]

        if probe:
            before = proc()
        start, cpu = monotonic_ns(), process_time_ns()
        try:
            result = original(*args, **kwargs)
            if mode == "case" and deep and detail and step == lo:
                import capture as cases

                cases.observe(
                    label,
                    args,
                    kwargs,
                    result,
                    out,
                    step,
                )
            return result
        finally:
            end = monotonic_ns()
            record = dict(
                step=entered,
                rank=rank,
                phase=label,
                cycle=cycle,
                direction=direction,
                start=start,
                end=end,
                cpu=process_time_ns() - cpu,
            )
            if (
                not worker
                and mode == "memory"
                and detail
                and lo <= entered <= hi
                and not deep
            ):
                record["peak"] = torch.cuda.max_memory_allocated()
                record["live"] = torch.cuda.memory_allocated()
                record["reserved"] = torch.cuda.memory_reserved()
                record["outside_estimate"] = (
                    torch.cuda.get_device_properties(rank).total_memory
                    - torch.cuda.mem_get_info()[0]
                    - record["reserved"]
                )
            if probe:
                record["proc"] = [before, proc()]
            if deep:
                record["inputs"] = [
                    (list(t.shape), list(t.stride()), str(t.dtype))
                    for t in (*args, *kwargs.values())
                    if torch.is_tensor(t)
                ]
            events.append(record)
            if mark:
                scope.__exit__(None, None, None)
                torch.cuda.nvtx.range_pop()
                if capture is not None:
                    capture.pop()
            if label == "backward":
                backward = False
            if label == "collate":
                sample = args[0][0]
                events.append(
                    dict(
                        step=step,
                        rank=rank,
                        phase="sample",
                        shapes={
                            k: list(v.shape)
                            for k, v in sample.items()
                            if torch.is_tensor(v)
                        },
                        counts={
                            k: int(sample[k].sum())
                            for k in ("token_mask", "atom_mask", "template_mask")
                            if k in sample and torch.is_tensor(sample[k])
                        },
                        chains=int(sample["asym_id"].unique().numel()),
                    )
                )
                flush()
                step += 1
            if label == "fetch_with_collate":
                flush()
                if mode == "perf" and detail and entered == hi:
                    import host_perf

                    host_perf.finish()

    setattr(obj, name, call)


if worker:
    from torch.utils.data._utils.fetch import _MapDatasetFetcher

    from openfold3.core.data.framework.single_datasets import base_of3

    instrument(_MapDatasetFetcher, "fetch", "fetch_with_collate")
    for method in (
        "create_all_features",
        "create_structure_features",
        "create_msa_features",
        "create_template_features",
    ):
        instrument(base_of3.BaseOF3Dataset, method)
    for method in ("process_target_structure_of3", "get_reference_conformer_data_of3"):
        instrument(base_of3, method)
    # Wrap the actual collator, including when it was unpickled by reference.
    init = _MapDatasetFetcher.__init__

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        instrument(self, "collate_fn", "collate")

    _MapDatasetFetcher.__init__ = setup


if __name__ == "__main__":
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

    from scripts.openbind import metrics, pilot_rank

    class Trace(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            if trainer.global_step != 200:
                raise ValueError("Incorrect resume")
            from openfold3.core.model.layers import (
                triangular_multiplicative_update as mult,
            )
            from openfold3.core.model.primitives import attention
            from openfold3.core.utils import grad_manager

            if mode == "case":
                instrument(torch.nn.functional, "layer_norm", deep=True)
            if mode in ("prefill", "paired"):
                from collections import deque

                self.buffer = deque()
                self.take = _MultiProcessingDataLoaderIter._next_data

                def fetch(iterator):
                    self.iterator = iterator
                    if self.buffer:
                        return self.buffer.popleft()
                    return self.take(iterator)

                _MultiProcessingDataLoaderIter._next_data = fetch
            instrument(_MultiProcessingDataLoaderIter, "_next_data", "wait")
            instrument(trainer.datamodule, "transfer_batch_to_device", "transfer")
            instrument(pl_module, "manual_backward", "backward")
            instrument(pl_module.loss, "forward", "loss")
            instrument(pl_module.ema, "update", "ema")
            instrument(trainer.strategy, "reduce")
            instrument(trainer.optimizers[0], "step", "adam")
            for name in (
                "clip_and_accumulate",
                "_sync_and_average_grads",
                "reset_accumulator",
            ):
                instrument(pl_module.grad_manager, name)
            for name in ("_flatten_dense_tensors", "_unflatten_dense_tensors"):
                instrument(grad_manager, name)
            for name in ("_attention", "_cueq_triangle_attn", "_triton_evo_attn"):
                instrument(attention, name, deep=True)
            instrument(mult, "_cueq_triangle_mult", deep=True)
            instrument(
                mult.BaseTriangleMultiplicativeUpdate, "_combine_projections", deep=True
            )
            for name in ("run_trunk", "_rollout", "_train_diffusion"):
                instrument(pl_module.model, name)
            for name, module in pl_module.model.named_modules():
                if name in (
                    "template_embedder",
                    "msa_module",
                    "pairformer_stack",
                    "aux_heads",
                    "sample_diffusion",
                ):
                    instrument(
                        module,
                        "forward",
                        "template" if name == "template_embedder" else name,
                    )
                elif type(module).__name__.startswith(
                    ("Triangle", "OuterProductMean", "SwiGLUTransition")
                ):
                    instrument(module, "forward", name, deep=True)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if step != trainer.global_step + 1 or step != batch_idx + 201:
                raise ValueError("Step mismatch")
            if step == int(os.getenv("STOP", "400")) + 1:
                torch.cuda.synchronize()
                self._flush_ready()
                trainer.strategy.barrier()
                (out / "prefix").write_text(str(step - 1))
                raise PrefixComplete()
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            global step, cycle, capture
            if mode in ("prefill", "paired") and step == 220:
                torch.cuda.synchronize()
                trainer.strategy.barrier()
                t0 = monotonic_ns()
                if mode == "prefill":
                    for _ in range(int(os.environ["STOP"]) - 220):
                        self.buffer.append(self.take(self.iterator))
                trainer.strategy.barrier()
                (out / "prime.json").write_text(
                    json.dumps(
                        dict(
                            prime_ms=(monotonic_ns() - t0) / 1e6,
                            depth=self.iterator._prefetch_factor,
                            queued=len(self.buffer),
                        )
                    )
                )
            if mode in ("prefill", "paired") and step == int(os.environ["STOP"]):
                torch.cuda.synchronize()
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            if trainer.global_step != step:
                raise ValueError("Optimizer step mismatch")
            events.append(
                dict(
                    step=step,
                    rank=rank,
                    phase="boundary",
                    time=monotonic_ns(),
                    allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                )
            )
            flush()
            if detail and step == lo - 1:
                if mode == "perf":
                    import host_perf

                    host_perf.start(out, "trainer")
                if mode == "cupti":
                    from scripts.openbind.profiling.cupti import Capture

                    capture = Capture(
                        out / "activity", os.environ["CUPTI_LIBRARY"]
                    ).start()
                if mode == "nsys":
                    torch.cuda.cudart().cudaProfilerStart()
                if mode == "torch":
                    self.prof = torch.profiler.profile()
                    self.prof.start()
                if mode == "memory":
                    torch.cuda.memory._record_memory_history(max_entries=600000)
            if detail and step == hi:
                if mode == "perf":
                    import host_perf

                    host_perf.finish()
                if capture is not None:
                    capture.stop()
                    capture = None
                if mode == "nsys":
                    torch.cuda.cudart().cudaProfilerStop()
                if mode == "torch":
                    self.prof.stop()
                    self.prof.export_chrome_trace(str(out / "trace.json"))
                    averages = self.prof.key_averages()
                    for key in (
                        "self_cpu_time_total",
                        "self_cuda_time_total",
                        "cuda_time_total",
                        "cpu_time_total",
                    ):
                        (out / key).write_text(
                            averages.table(sort_by=key, row_limit=-1)
                        )
                if mode == "memory":
                    torch.cuda.memory._dump_snapshot(str(out / "snapshot.pickle"))
                    torch.cuda.memory._record_memory_history(enabled=None)
            step += 1
            cycle = -1

    metrics.UpdateMetrics = Trace
    with suppress(PrefixComplete):
        pilot_rank.main(Path(sys.argv[1]))
