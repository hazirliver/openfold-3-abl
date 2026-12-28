"""Crossover schedule for the real 768 transformer. Only for the private runner."""

import gc
import json
import math
import random
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.token_replay import TokenReplay


def schedule(role):
    """Complementary treatments across arms, globally consistent across ranks."""
    require(role in ("original", "tiles"), "Unexpected arm")
    sequence = [False, True] * 10
    rng = random.Random(10335)
    for _ in range(9):
        block = [True, False] * 10
        rng.shuffle(block)
        sequence.extend(flag == (role == "tiles") for flag in block)
    return sequence


def validate(result, rank, role):
    require(result["rank"] == rank and result["role"] == role, "Different sampler role")
    for i, (row, trial) in enumerate(
        zip(result["rows"], schedule(role), strict=True), 201
    ):
        require(
            row["step"] == i
            and row["graph"] is trial
            and row["calls"] == 20
            and math.isfinite(row["ms"])
            and row["ms"] > 0,
            "Missing rollout",
        )
    require(
        all(
            201 <= i <= 400 and gen in range(3) and ns >= 0
            for i, gen, ns in result["gc"]
        ),
        "GC clock mismatch",
    )


@contextmanager
def instrument(metrics, folder, rank, role):
    import torch

    sequence = schedule(role)
    step = 201
    spans = []
    pauses = []
    collecting = None
    stack = ExitStack()

    def collection(event, info):
        nonlocal collecting
        if event == "start":
            collecting = perf_counter_ns()
        elif collecting is not None and step <= 400:
            pauses.append((step, info["generation"], perf_counter_ns() - collecting))
            collecting = None

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            sampler = pl_module.model.sample_diffusion
            tokens = TokenReplay(sampler)
            invoke = sampler.forward
            gc.callbacks.append(collection)
            stack.callback(gc.callbacks.remove, collection)

            def run(*args, **kwargs):
                require(
                    step == 201 + len(spans)
                    and not torch.is_grad_enabled()
                    and len(kwargs["noise_schedule"]) == 21,
                    "Wrong rollout",
                )
                trial = sequence[step - 201]
                calls = 0

                def use(**data):
                    nonlocal calls
                    calls += 1
                    return tokens.replay(**data) if trial else tokens.call(**data)

                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                with patch.object(tokens.module, "forward", use):
                    begin.record()
                    output = invoke(*args, **kwargs)
                    end.record()
                require(calls == 20, "Unexpected denoising length")
                spans.append((step, trial, calls, begin, end))
                return output

            stack.enter_context(patch.object(sampler, "forward", run))

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal step
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            require(step == trainer.global_step == 200 + len(spans), "Wrong step")
            step += 1

    with stack, patch.object(metrics, "UpdateMetrics", Metrics):
        yield
    require(step == 401, "Incomplete training")
    torch.cuda.synchronize()
    rows = [
        dict(step=i, graph=flag, calls=n, ms=a.elapsed_time(b))
        for i, flag, n, a, b in spans
    ]
    result = dict(rank=rank, role=role, rows=rows, gc=pauses)
    validate(result, rank, role)
    with (folder / f"rank-{rank}/sampler-switch.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
