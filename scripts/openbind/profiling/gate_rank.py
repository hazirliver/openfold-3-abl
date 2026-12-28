"""Two synchronous 768 timing arms, using the normal pilot and its metrics.

Only the gated arm installs the fast per-update tracker. Both arms record the
same three host-resource snapshots. Receipts are written after training.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import gate_fast, queue_thread
else:
    import gate_fast
    import queue_thread

KEYS = ("candidate-unfused", "candidate-gated")
FIELDS = (
    "recycles",
    "no_grad",
    "forward",
    "recompute",
    "backward",
    "fused_calls",
    "grad_dense",
)


def require(ok):
    if not ok:
        raise ValueError("Invalid gate timing run or coverage")


def coverage(attempt, gated):
    """Validate the exact eight file sets and reconcile all timed-arm receipts."""
    attempt = Path(attempt)
    dirs = [attempt / f"rank-{r}" for r in range(8)]
    require(
        type(gated) is bool
        and not attempt.is_symlink()
        and sorted(attempt.glob("rank-*")) == dirs
    )
    totals = dict.fromkeys(FIELDS, 0)
    snapshots = updates = 0
    schedule = []
    for rank, directory in enumerate(dirs):
        resource = directory / "resource-check.json"
        proof_file = directory / "gate-coverage.json"
        files = {resource, proof_file} if gated else {resource}
        require(
            not directory.is_symlink()
            and directory.is_dir()
            and set(directory.iterdir()) == files
            and all(not path.is_symlink() and path.is_file() for path in files)
        )
        resources = json.loads(resource.read_bytes())
        queue_thread.validate_resources(resources, count=200)
        snapshots += len(resources)
        if not gated:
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
            proof = gate_fast.validate(row["proof"], crop=768)
            if rank == 0:
                schedule.append(proof["recycles"])
            else:
                require(proof["recycles"] == schedule[step - 201])
            for field in FIELDS:
                totals[field] += proof[field]
            updates += 1
    return dict(
        ranks=len(dirs),
        updates=200,
        snapshots=snapshots,
        rank_updates=updates,
        **totals,
    )


def run(path, rank, key, directory, metrics, pilot_rank):
    """Attach inside the existing callbacks for updates 201 through 400."""
    require(type(rank) is int and rank in range(8) and key in KEYS)
    gated = key == KEYS[1]
    directory.mkdir(mode=0o700)
    resources, rows = [], []
    tracker = None
    completed = 0
    started = active = failed = False

    def cleanup():
        nonlocal tracker
        if tracker is not None:
            tracker.remove()
            tracker = None

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            nonlocal started
            super().on_train_start(trainer, pl_module)
            require(
                not started
                and self.observer is not None
                and self.warmup == 20
                and trainer.global_step == 200
                and trainer.world_size == 8
                and trainer.global_rank == trainer.local_rank == rank
            )
            started = True

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal tracker, active
            require(
                started
                and not active
                and not failed
                and tracker is None
                and completed == batch_idx < 200
                and trainer.global_step == 200 + completed
            )
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            active = True
            if gated:
                tracker = gate_fast.install(pl_module.model, crop=768)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal tracker, completed, active
            step = completed + 201
            require(
                active
                and not failed
                and trainer.global_step == step
                and batch_idx == completed
                and (tracker is not None) == gated
                and len(self.microbatches) == 1
            )
            draw = self.microbatches[0]
            require(
                draw["batch_idx"] == batch_idx
                and draw["tokens"] == 768
                and type(draw["recycles"]) is int
                and draw["recycles"] in range(4)
            )
            if gated:
                proof = gate_fast.validate(tracker.close(), crop=768)
                tracker = None
                require(proof["recycles"] == draw["recycles"])
                rows.append(dict(rank=rank, step=step, proof=proof))
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            if step in (201, 220, 400):
                resources.append(queue_thread.usage(step))
            active = False
            completed += 1

        def on_exception(self, trainer, pl_module, exception):
            nonlocal failed
            failed = True
            cleanup()
            super().on_exception(trainer, pl_module, exception)

    with patch.object(metrics, "UpdateMetrics", Metrics):
        try:
            pilot_rank.main(path)
            require(not failed and not active and completed == 200 and tracker is None)
        finally:
            cleanup()
    queue_thread.validate_resources(resources, count=200)
    with (directory / "resource-check.json").open("x") as stream:
        json.dump(resources, stream, allow_nan=False)
    if gated:
        with (directory / "gate-coverage.json").open("x") as stream:
            json.dump(rows, stream, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import rerun

    root = Path(os.environ["PAIR_ROOT"])
    plan = json.loads((root / "plan.json").read_bytes())
    rerun.validate_gate_pair(plan)
    rank = int(os.environ["SLURM_PROCID"])
    attempt = Path(os.environ["ATTEMPT"])
    key = os.environ["RUN_KEY"]
    source = Path(gate_fast.trial.__file__)
    require(
        plan["case"] == "gate-pair"
        and tuple(rerun.GATE_KEYS) == KEYS
        and key in KEYS
        and os.environ["MODE"] == "off"
        and os.environ["STOP"] == "400"
        and not os.getenv("OF3_REPLAY")
        and not os.getenv("OF3_OUTER_ONLY")
        and attempt.parent == root / "candidate"
        and not attempt.is_symlink()
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / key
        and rerun.sha(Path(__file__)) == plan["gate_rank_sha256"]
        and rerun.sha(Path(gate_fast.__file__)) == plan["gate_fast_sha256"]
        and rerun.sha(source) == plan["gate_trial_sha256"]
        and rerun.sha(source.with_name("gate_bf16.py")) == plan["gate_kernel_sha256"]
        and rerun.sha(Path(queue_thread.__file__)) == rerun.RECEIVER_SHA256
    )
    run(Path(sys.argv[1]), rank, key, attempt / f"rank-{rank}", metrics, pilot_rank)
