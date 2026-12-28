"""Run a synchronous stock/packed timing arm and verify BMM dispatch coverage.

The timing receipt records dispatch counts only. Numerical checks belong to
the separate packing smoke. Both arms use the normal pilot's metrics and
capture the same three host-resource snapshots, without a loader wrapper.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import bmm_pack_fast, queue_thread


def require(ok):
    if not ok:
        raise ValueError("Invalid BMM timing run")


def coverage(folder, packed):
    """Validate both file sets offline. Only packed steps have product proofs."""
    folder = Path(folder)
    dirs = [folder / f"rank-{rank}" for rank in range(8)]
    require(
        type(packed) is bool
        and not folder.is_symlink()
        and sorted(folder.glob("rank-*")) == dirs
    )
    products = operands = updates = snapshots = 0
    for rank, directory in enumerate(dirs):
        resource = directory / "resource-check.json"
        checks = directory / "bmm-coverage.json"
        files = {resource, checks} if packed else {resource}
        require(
            not directory.is_symlink()
            and directory.is_dir()
            and set(directory.iterdir()) == files
            and all(not path.is_symlink() and path.is_file() for path in files)
        )
        resources = json.loads(resource.read_bytes())
        queue_thread.validate_resources(resources, count=200)
        snapshots += len(resources)
        if not packed:
            continue
        rows = json.loads(checks.read_bytes())
        require(type(rows) is list and len(rows) == 200)
        for step, row in enumerate(rows, 201):
            require(
                type(row) is dict
                and row.keys() == {"rank", "step", "proof"}
                and type(row["rank"]) is type(row["step"]) is int
                and (row["rank"], row["step"]) == (rank, step)
            )
            proof = bmm_pack_fast.validate(row["proof"], crop=768)
            products += proof["packed_products"]
            operands += proof["packed_operands"]
            updates += 1
    return dict(
        ranks=len(dirs),
        updates=200,
        snapshots=snapshots,
        rank_updates=updates,
        packed_products=products,
        packed_operands=operands,
    )


def run(path, rank, key, directory, metrics, pilot_rank):
    require(type(rank) is int and rank in range(8))
    require(key in ("candidate-stock", "candidate-pack"))
    packed = key == "candidate-pack"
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
            if packed:
                tracker = bmm_pack_fast.install(pl_module.model, crop=768)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal tracker, completed
            step = completed + 201
            require(
                trainer.global_step == step
                and batch_idx == completed
                and (tracker is not None) == packed
            )
            if packed:
                proof = tracker.close()
                tracker = None
                bmm_pack_fast.validate(proof, crop=768)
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
    if packed:
        with (directory / "bmm-coverage.json").open("x") as stream:
            json.dump(rows, stream, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import (
        bmm_observer,
        bmm_pack_trial,
        check_bmm_pack,
        rerun,
    )

    root = Path(os.environ["PAIR_ROOT"])
    plan = json.loads((root / "plan.json").read_bytes())
    rerun.validate_bmm_pair(plan)
    rank = int(os.environ["SLURM_PROCID"])
    attempt = Path(os.environ["ATTEMPT"])
    key = os.environ["RUN_KEY"]
    require(
        os.environ["MODE"] == "off"
        and os.environ["STOP"] == "400"
        and attempt.parent == root / "candidate"
        and not attempt.is_symlink()
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / key
        and rerun.sha(Path(__file__)) == rerun.BMM_RANK
        and rerun.sha(Path(bmm_pack_fast.__file__)) == rerun.BMM_FAST
        and rerun.sha(Path(bmm_pack_trial.__file__)) == rerun.BMM_TRIAL
        and rerun.sha(Path(check_bmm_pack.__file__)) == rerun.BMM_PACK
        and rerun.sha(Path(bmm_observer.__file__)) == rerun.BMM_OBSERVER
        and rerun.sha(Path(queue_thread.__file__)) == rerun.RECEIVER_SHA256
    )
    run(Path(sys.argv[1]), rank, key, attempt / f"rank-{rank}", metrics, pilot_rank)
