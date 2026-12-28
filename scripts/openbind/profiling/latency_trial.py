"""One isolated H100 training arm with graph replay and post-clip flat reduction.

Only the private staging adapter enables this module. Compare both new paths
against live inputs during warmup. Leave clipping, accumulation, optimizer,
scheduler, EMA, gradient norm logging and precision under the regular runner.
"""

import json
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.token_replay import TokenReplay


def validate(row, rank):
    require(row["rank"] == rank and 0 <= rank < 8, "Unexpected rank")
    require(row["graphs"] == 3980 and row["checked_calls"] == 100, "Graph coverage")
    require(
        row["elements"] == 368293788 and row["parameters"] == 4147,
        "Unexpected optimizer geometry",
    )
    for i, r in enumerate(row["updates"], 201):
        require(
            r["step"] == i and r["compared"] is (i <= 220) and 0 < r["active"] <= 4147,
            "Incomplete live gradient screen",
        )
    require(len(row["updates"]) == 200, "Incomplete training")


@contextmanager
def instrument(metrics, folder, rank, role):
    import torch
    import torch.distributed as dist

    from scripts.openbind.profiling.flat_postclip import FlatPostclip

    require(role == "tiles", "This run must use both tuned kernels")
    stack = ExitStack()
    updates = []
    step = 201
    pool = tokens = None
    checked = 0

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            nonlocal tokens
            super().on_train_start(trainer, pl_module)
            require(
                trainer.world_size == dist.get_world_size() == 8
                and trainer.global_rank == rank,
                "Wrong world",
            )
            sampler = pl_module.model.sample_diffusion
            tokens = TokenReplay(sampler)
            tokens.check = False
            invoke = sampler.forward
            mgr = pl_module.grad_manager
            original = mgr.sync_and_average_grads

            def sample(*args, **kwargs):
                require(
                    len(kwargs["noise_schedule"]) == 21 and not torch.is_grad_enabled(),
                    "Unexpected rollout",
                )
                calls = 0

                def use(**data):
                    nonlocal calls, checked
                    calls += 1
                    if step == 201:
                        return tokens.call(**data)
                    result = tokens.replay(**data)
                    if step <= 206:
                        reference = tokens.call(**data)
                        require(
                            result.dtype == reference.dtype
                            and result.shape == reference.shape
                            and torch.equal(
                                result.contiguous().view(torch.uint8),
                                reference.contiguous().view(torch.uint8),
                            ),
                            "Transformer output drift",
                        )
                        checked += 1
                    return result

                with patch.object(tokens.module, "forward", use):
                    value = invoke(*args, **kwargs)
                require(calls == 20, "Wrong rollout length")
                return value

            @torch.no_grad()
            def reduce():
                nonlocal pool
                require(
                    step == 201 + len(updates) and mgr.accum_count == 1,
                    "Unexpected reduction schedule",
                )
                if pool is None:
                    pool = FlatPostclip(mgr, dist.group.WORLD)
                    require(
                        len(pool.buckets) == 1
                        and len(pool.params) == 4147
                        and pool.buckets[0].flat.numel() == 368293788,
                        "Expected one gradient bucket",
                    )
                if step <= 220:
                    # Use the real strategy, with logging handled once by the trial.
                    with patch.object(
                        mgr, "log_unclipped_grad_metrics", lambda **_: None
                    ):
                        original()
                    grad = torch.cat([p.grad.reshape(-1) for p in pool.params])
                pool.sync()
                if step <= 220:
                    require(
                        torch.equal(
                            grad.view(torch.int32),
                            pool.buckets[0].flat.view(torch.int32),
                        ),
                        "Different reduced gradient bytes",
                    )
                updates.append(
                    dict(
                        step=step,
                        compared=step <= 220,
                        active=len(mgr.parameter_participation_counts),
                    )
                )

            stack.enter_context(patch.object(sampler, "forward", sample))
            stack.enter_context(patch.object(mgr, "sync_and_average_grads", reduce))

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal step
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            require(
                step == trainer.global_step == 200 + len(updates),
                "Missing optimizer step",
            )
            step += 1

    with stack, patch.object(metrics, "UpdateMetrics", Metrics):
        yield
    row = dict(
        rank=rank,
        updates=updates,
        graphs=tokens.count,
        checked_calls=checked,
        elements=pool.buckets[0].flat.numel(),
        parameters=len(pool.params),
    )
    validate(row, rank)
    with (folder / f"rank-{rank}/latency.json").open("x") as f:
        json.dump(row, f, allow_nan=False)
