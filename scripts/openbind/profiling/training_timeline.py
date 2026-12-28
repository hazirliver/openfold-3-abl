"""Private observer for full 768 replays with a guarded Nsight Systems window.

Capture device stream intervals without a barrier at each boundary. The host
clock is comparable across processes on this single worker. CUDA clocks are
relative to each device's first event. Keep the raw rank logs on that host.
"""

import gc
import json
import os
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from time import perf_counter_ns as clock
from time import thread_time_ns
from unittest.mock import patch

FIRST = 232
LAST = {0: 238, 3: 245}
SHAPES = (3, 233)
ENV = "OF3_TIMELINE_PROFILER"
LAYERS = {
    "template_embedder",
    "msa_module",
    "pairformer_stack",
    "aux_heads",
    "sample_diffusion",
}


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def profiler(rank, argv, env):
    """Re-exec only the training rank, before importing CUDA or the trainer."""
    _require(type(rank) is int and rank in range(8), "Unexpected rank")
    marker = f"{env['SLURM_JOB_ID']}-{rank}"
    if ENV in env:
        _require(env[ENV] == marker, "Wrong profiling process")
        return
    output = Path(env["ATTEMPT"]) / f"timeline-{rank}"
    _require(not list(output.parent.glob(output.name + ".*")), "Stale trace")
    command = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=node",
        "-c",
        "cudaProfilerApi",
        "--capture-range-end=stop",
        "--export=sqlite",
        "-o",
        str(output),
        sys.executable,
        *argv,
    ]
    os.execvpe(command[0], command, dict(env, **{ENV: marker}))


def _checkpoint(getter, observer):
    """Give each checkpoint closure one ID shared across forward and replay."""

    @wraps(getter)
    def resolve(*args, **kwargs):
        checkpoint = getter(*args, **kwargs)
        if not observer.capturing:
            return checkpoint

        @wraps(checkpoint)
        def call(function, *values, **options):
            observer.sequence += 1
            key = observer.sequence
            calls = 0

            @wraps(function)
            def part(*inputs, **kw):
                nonlocal calls
                phase = "recompute" if calls else "forward"
                calls += 1
                with observer.range(f"checkpoint/{key}/{phase}"):
                    return function(*inputs, **kw)

            return checkpoint(part, *values, **options)

        return call

    return resolve


class Timeline:
    def __init__(self, rank, cuda):
        self.rank = rank
        self.cuda = cuda
        self.step = 201
        self.pending = []
        self.rows = []
        self.gc = []
        self.collecting = None
        self.active = False
        self.capturing = False
        self.sequence = 0
        self.stack = ExitStack()
        self.shape_scope = ExitStack()

    def collection(self, event, info):
        if event == "start":
            self.collecting = clock()
        elif self.collecting is not None:
            self.gc.append((self.step, info["generation"], self.collecting, clock()))
            self.collecting = None

    def event(self):
        event = self.cuda.Event(enable_timing=True)
        stream = self.cuda.current_stream()
        start = clock()
        event.record(stream)
        return start, thread_time_ns(), event, stream.cuda_stream

    def calibrate(self):
        start, _, event, _ = self.event()
        event.synchronize()
        return (start, clock()), event

    def range(self, label):
        if self.capturing:
            return self.cuda.nvtx.range(f"u{self.step}/r{self.rank}/{label}")
        return nullcontext()

    @contextmanager
    def span(self, label):
        row = [self.step, label, self.event()]
        self.pending.append(row)
        try:
            with self.range(label):
                yield
        finally:
            row.append(self.event())

    def hook(self, owner, method, label=None):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            name = label or method
            if name == "reduce":
                tensor = args[0] if args else kwargs.get("tensor")
                if hasattr(tensor, "numel"):
                    name += f"/{tensor.numel()}"
            with self.span(name):
                return original(*args, **kwargs)

        self.stack.enter_context(patch.object(owner, method, timed))

    def attach(self, trainer, model):
        from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

        from openfold3.core.utils import checkpointing, grad_manager

        _require(
            trainer.global_step == 200 and trainer.global_rank == self.rank,
            "Unexpected replay start",
        )
        self.start, self.anchor = self.calibrate()
        self.hook(_MultiProcessingDataLoaderIter, "_next_data", "wait")
        self.hook(trainer.datamodule, "transfer_batch_to_device", "transfer")
        self.hook(model, "manual_backward", "backward")
        self.hook(model.loss, "forward", "loss")
        self.hook(model.ema, "update", "ema")
        self.hook(trainer.optimizers[0], "step", "adam")
        self.hook(trainer.strategy, "reduce")
        for name in (
            "clip_and_accumulate",
            "_sync_and_average_grads",
            "reset_accumulator",
        ):
            self.hook(model.grad_manager, name)
        for name in ("_flatten_dense_tensors", "_unflatten_dense_tensors"):
            self.hook(grad_manager, name)
        for name in ("run_trunk", "_rollout", "_train_diffusion"):
            self.hook(model.model, name)
        for name, layer in model.model.named_modules():
            if name in LAYERS:
                self.hook(layer, "forward", name)
        checkpoint = _checkpoint(checkpointing.get_checkpoint_fn, self)
        self.stack.enter_context(
            patch.object(checkpointing, "get_checkpoint_fn", checkpoint)
        )
        gc.callbacks.append(self.collection)
        self.stack.callback(gc.callbacks.remove, self.collection)
        self.active = True

    def advance(self, step):
        import torch

        _require(step == self.step <= 400, "Incomplete update schedule")
        self.shape_scope.close()
        if step == LAST.get(self.rank, 234):
            _require(self.capturing, "Missing capture start")
            self.cuda.check_error(self.cuda.cudart().cudaProfilerStop())
            self.capturing = False
        stats = self.cuda.memory_stats()
        self.rows.append(
            dict(
                step=step,
                end=clock(),
                allocated=stats["allocated_bytes.all.current"],
                peak=stats["allocated_bytes.all.peak"],
                reserved=stats["reserved_bytes.all.current"],
                retries=stats["num_alloc_retries"],
            )
        )
        self.step += 1
        if step == 400:
            self.active = False
        if self.step == FIRST:
            self.cuda.check_error(self.cuda.cudart().cudaProfilerStart())
            self.capturing = True
        if (self.rank, self.step) == SHAPES:
            # One interior update gets sequence and stashed sequence tags on
            # autograd engine threads. Their synchronization is diagnostic.
            self.shape_scope.enter_context(
                torch.autograd.profiler.emit_nvtx(record_shapes=True)
            )

    def finish(self):
        _require(self.step == 401 and not self.capturing, "Short diagnostic replay")
        end, stop = self.calibrate()
        streams = {}
        spans = []
        for step, label, begin, finish in self.pending:
            a, ac, first, source = begin
            b, bc, last, target = finish
            spans.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[a, b],
                    thread_ns=bc - ac,
                    streams=[
                        streams.setdefault(key, len(streams))
                        for key in (source, target)
                    ],
                    cuda_ms=[
                        self.anchor.elapsed_time(first),
                        self.anchor.elapsed_time(last),
                    ],
                )
            )
        return dict(
            version=1,
            rank=self.rank,
            start=self.start,
            end=end,
            elapsed_ms=self.anchor.elapsed_time(stop),
            gc=self.gc,
            spans=spans,
            memory=self.rows,
            checkpoints=self.sequence,
            capture=[FIRST, LAST.get(self.rank, 234)],
        )


@contextmanager
def instrument(metrics, folder, rank):
    import torch

    probe = Timeline(rank, torch.cuda)

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            probe.attach(trainer, pl_module)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            with probe.span("metrics"):
                super().on_train_batch_end(
                    trainer, pl_module, outputs, batch, batch_idx
                )
            probe.advance(trainer.global_step)

    with (
        probe.stack,
        probe.shape_scope,
        patch.object(metrics, "UpdateMetrics", Metrics),
    ):
        yield
    path = folder / f"rank-{rank}/timeline.json"
    with path.open("x") as out:
        json.dump(probe.finish(), out, allow_nan=False)
