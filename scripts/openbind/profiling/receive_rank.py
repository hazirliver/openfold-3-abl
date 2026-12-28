"""Run the normal pilot on both arms of the ordered receiver comparison."""

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


def require(ok):
    if not ok:
        raise ValueError("Invalid clean receiver run")


def run(path, rank, key, directory, metrics, pilot_rank, queue_thread):
    """Install only the selected loader and three host resource snapshots."""
    require(key in ("candidate-sync", "candidate-receive") and rank in range(8))
    directory.mkdir(mode=0o700)
    scope = (
        queue_thread.training_prefix(rank, count=200)
        if key == "candidate-receive"
        else nullcontext()
    )
    resources = []
    with scope as receiver:

        class Metrics(metrics.UpdateMetrics):
            def on_fit_start(self, trainer, pl_module):
                super().on_fit_start(trainer, pl_module)
                if receiver is not None:
                    receiver.attach(trainer)

            def on_train_start(self, trainer, pl_module):
                super().on_train_start(trainer, pl_module)
                require(
                    self.observer is not None
                    and self.warmup == 20
                    and trainer.global_step == 200
                    and trainer.world_size == 8
                    and trainer.global_rank == trainer.local_rank == rank
                )

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                super().on_train_batch_end(
                    trainer, pl_module, outputs, batch, batch_idx
                )
                if self.step in (201, 220, 400):
                    resources.append(queue_thread.usage(self.step))

        with patch.object(metrics, "UpdateMetrics", Metrics):
            pilot_rank.main(path)
        require([r["step"] for r in resources] == [201, 220, 400])
        if receiver is not None:
            proof = dict(rank=rank, resources=resources, deliveries=receiver.receipt())
            queue_thread.check_record(proof, rank, count=200)
    with (directory / "resource-check.json").open("x") as stream:
        json.dump(resources, stream, allow_nan=False)
    if receiver is not None:
        with (directory / "receiver.json").open("x") as stream:
            json.dump(proof, stream, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import queue_thread, rerun

    root = Path(os.environ["PAIR_ROOT"])
    plan = json.loads((root / "plan.json").read_bytes())
    rerun.validate_receiver_pair(plan)
    rank = int(os.environ["SLURM_PROCID"])
    attempt = Path(os.environ["ATTEMPT"])
    key = os.environ["RUN_KEY"]
    require(
        os.environ["MODE"] == "off"
        and os.environ["STOP"] == "400"
        and attempt.parent == root / "candidate"
        and not attempt.is_symlink()
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / key
        and rerun.sha(Path(__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
    )
    run(
        Path(sys.argv[1]),
        rank,
        key,
        attempt / f"rank-{rank}",
        metrics,
        pilot_rank,
        queue_thread,
    )
