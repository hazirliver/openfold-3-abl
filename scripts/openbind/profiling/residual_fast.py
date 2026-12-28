"""Synchronous 768 timing pair with the BF16 residual primitive from 9415.

The plain rank runs the unmodified pilot. The fused rank records actual
forward, checkpoint replay and autograd visits. Only metadata is inspected
on this path. Numerical comparisons and RNG snapshots belong to the smoke.
Neither rank changes the loader or writes coverage inside the timed loop.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import queue_thread
    from scripts.openbind.profiling import residual_trial as trial
else:
    import queue_thread
    import residual_trial as trial

KEYS = ("candidate-plain", "candidate-fused")
FIELDS = (
    "recycles",
    "no_grad",
    "forward",
    "recompute",
    "backward",
    "dense",
    "transposed",
    "grad_dense",
    "grad_transposed",
    "fused_calls",
)


def require(ok):
    if not ok:
        raise ValueError("Invalid residual timing dispatch or coverage")


def _validate(row, crop):
    require(type(row) is dict and all(type(v) is int for v in row.values()))
    r = row.get("recycles")
    require(r in range(4))
    # All forty rank-updates of 9415 had this same upstream layout split.
    require(
        row
        == dict(
            version=1,
            crop=crop,
            blocks=52,
            recycles=r,
            no_grad=208 * r,
            forward=208,
            recompute=208,
            backward=208,
            dense=156 * (r + 2),
            transposed=52 * (r + 2),
            grad_dense=156,
            grad_transposed=52,
            fused_calls=208 * (r + 2),
        )
    )
    return row


def validate(row, crop=768):
    """Check one timing proof using only the standard library."""
    require(type(crop) is int and crop == 768)
    return _validate(row, crop)


class _Timing:
    """Keep the trial's pinned method bindings. Replace only its shadow add."""

    def __init__(self, scope):
        self.scope = scope
        self.kernel = scope.kernel
        n = scope.crop
        self.mask_shape = (1, 1, n, 128)
        self.mask_stride = (n * 128, n * 128, 128, 1)
        scope.hooks.enter_context(patch.object(scope, "_add", self))

    def _watch(self, site, node):
        import torch

        from scripts.openbind.profiling.residual_bf16 import _Residual

        require(type(node) is _Residual._backward_cls)
        scope = self.scope

        def after(inputs, outputs):
            visits = scope.visits[site]
            require(
                not scope.closed
                and not torch.is_grad_enabled()
                and visits["forward"] == visits["recompute"] == 1
                and not visits["backward"]
                and len(inputs) == 3
                and inputs[2] is None
                and len(outputs) == 1
            )
            layout = scope._layout(outputs[0])
            require(scope._layout(inputs[0]) == layout)
            scope._layout(inputs[1])
            scope.counts["grad_" + layout] += 1
            visits["backward"] += 1

        scope.hooks.callback(node.register_hook(after).remove)

    def __call__(self, site, pair, z, update):
        import torch

        scope = self.scope
        require(not scope.closed and scope.kernel is self.kernel)
        layout = scope._layout(z)
        require(
            layout == ("transposed" if site % 4 == 3 else "dense")
            and scope._layout(update) == "dense"
        )
        visits = scope.visits[site]
        grad = torch.is_grad_enabled()
        if grad:
            replay = torch._C._current_graph_task_id() >= 0
            phase = "recompute" if replay else "forward"
            require(
                z.requires_grad
                and update.requires_grad
                and not visits[phase]
                and visits["forward"] == int(replay)
            )
        else:
            phase = "no_grad"
            require(not visits["forward"] and visits["no_grad"] < 3)

        # The source-locked DropoutRowwise collapses axis -3, allocates ones
        # from the update and calls this very child once. Its only remaining
        # operation (the full-size multiply) belongs in the fused kernel.
        # Refuse existing dropout hooks before taking this shortened path.
        row = trial._dropout(pair)
        mask = row.dropout(update.new_ones(self.mask_shape))
        require(mask.stride() == self.mask_stride)
        result = self.kernel(z, update, mask)
        require(
            result.requires_grad == grad
            and scope._layout(result) == layout
            and result.data_ptr() not in (z.data_ptr(), update.data_ptr())
        )
        if phase == "forward":
            self._watch(site, result.grad_fn)
        visits[phase] += 1
        scope.counts[layout] += 1
        scope.counts["fused_calls"] += 1
        return result

    def remove(self):
        self.scope.remove()

    def close(self):
        scope = self.scope
        try:
            require(
                not scope.closed
                and scope._add is self
                and scope.kernel is self.kernel
                and not scope.saved
                and not scope.pending
                and len(scope.visits) == 208
            )
            r = scope.visits[0]["no_grad"]
            expected = Counter(no_grad=r, forward=1, recompute=1, backward=1)
            require(all(v == expected for v in scope.visits))
            counts = scope.counts.copy()
            for visits in scope.visits:
                counts.update(visits)
            counts.setdefault("no_grad", 0)
            row = dict(version=1, crop=scope.crop, blocks=52, recycles=r, **counts)
            return _validate(row, scope.crop)
        finally:
            self.remove()


def install(model, crop=768):
    """Bind for one update. Close after backward and remove on abort."""
    scope = trial.install(model, crop=crop)
    try:
        return _Timing(scope)
    except BaseException:
        scope.remove()
        raise


def coverage(folder, fused):
    """Verify all eight rank directories and sum only observed fused visits."""
    folder = Path(folder)
    dirs = [folder / f"rank-{i}" for i in range(8)]
    require(
        type(fused) is bool
        and not folder.is_symlink()
        and sorted(folder.glob("rank-*")) == dirs
    )
    totals = dict.fromkeys(FIELDS, 0)
    updates = snapshots = 0
    schedule = []
    for rank, directory in enumerate(dirs):
        resource = directory / "resource-check.json"
        proof_file = directory / "residual-coverage.json"
        files = {resource, proof_file} if fused else {resource}
        require(
            not directory.is_symlink()
            and directory.is_dir()
            and set(directory.iterdir()) == files
            and all(not path.is_symlink() and path.is_file() for path in files)
        )
        resources = json.loads(resource.read_bytes())
        queue_thread.validate_resources(resources, count=200)
        snapshots += len(resources)
        if not fused:
            continue
        rows = json.loads(proof_file.read_bytes())
        require(type(rows) is list and len(rows) == 200)
        for step, row in enumerate(rows, 201):
            require(
                type(row) is dict
                and row.keys() == {"rank", "step", "proof"}
                and type(row["rank"]) is type(row["step"]) is int
                and (row["rank"], row["step"]) == (rank, step)
            )
            proof = validate(row["proof"])
            if rank == 0:
                schedule.append(proof["recycles"])
            else:
                require(proof["recycles"] == schedule[step - 201])
            for name in FIELDS:
                totals[name] += proof[name]
            updates += 1
    return dict(
        ranks=8, updates=200, snapshots=snapshots, rank_updates=updates, **totals
    )


def run(path, rank, key, directory, metrics, pilot_rank):
    """Attach at the existing metric boundaries for exactly 200 updates."""
    require(type(rank) is int and rank in range(8) and key in KEYS)
    fused = key == "candidate-fused"
    directory.mkdir(mode=0o700)
    resources, rows = [], []
    tracker = None
    completed = 0

    def abort():
        nonlocal tracker
        if tracker is not None:
            tracker.remove()
            tracker = None

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            require(
                self.observer is not None
                and self.warmup == 20
                and trainer.global_step == 200
                and trainer.world_size == 8
                and trainer.global_rank == trainer.local_rank == rank
            )

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal tracker
            require(
                tracker is None
                and completed == batch_idx < 200
                and trainer.global_step == 200 + completed
            )
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            if fused:
                tracker = install(pl_module.model, crop=768)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal tracker, completed
            step = completed + 201
            require(
                trainer.global_step == step
                and batch_idx == completed
                and (tracker is not None) == fused
                and len(self.microbatches) == 1
            )
            draw = self.microbatches[0]
            require(
                draw["batch_idx"] == batch_idx
                and draw["tokens"] == 768
                and type(draw["recycles"]) is int
                and draw["recycles"] in range(4)
            )
            if fused:
                proof = validate(tracker.close())
                tracker = None
                require(proof["recycles"] == draw["recycles"])
                rows.append(dict(rank=rank, step=step, proof=proof))
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            if step in (201, 220, 400):
                resources.append(queue_thread.usage(step))
            completed += 1

        def on_exception(self, trainer, pl_module, exception):
            abort()
            super().on_exception(trainer, pl_module, exception)

    with patch.object(metrics, "UpdateMetrics", Metrics):
        try:
            pilot_rank.main(path)
            require(completed == 200 and tracker is None)
        finally:
            abort()
    queue_thread.validate_resources(resources, count=200)
    with (directory / "resource-check.json").open("x") as stream:
        json.dump(resources, stream, allow_nan=False)
    if fused:
        with (directory / "residual-coverage.json").open("x") as stream:
            json.dump(rows, stream, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import rerun

    root = Path(os.environ["PAIR_ROOT"])
    rerun.validate_residual_pair(json.loads((root / "plan.json").read_bytes()))
    rank = int(os.environ["SLURM_PROCID"])
    attempt = Path(os.environ["ATTEMPT"])
    key = os.environ["RUN_KEY"]
    source = Path(trial.__file__)
    require(
        os.environ["MODE"] == "off"
        and os.environ["STOP"] == "400"
        and attempt.parent == root / "candidate"
        and not attempt.is_symlink()
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / key
        and rerun.sha(Path(__file__)) == rerun.RESIDUAL_FAST
        and rerun.sha(source) == rerun.RESIDUAL_TRIAL
        and rerun.sha(source.with_name("residual_bf16.py")) == rerun.RESIDUAL_BF16
        and rerun.sha(Path(queue_thread.__file__)) == rerun.RECEIVER_SHA256
    )
    run(Path(sys.argv[1]), rank, key, attempt / f"rank-{rank}", metrics, pilot_rank)
