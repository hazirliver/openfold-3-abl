"""Passively observe trainer GC and host gradient synchronization on both ZIP arms.

Use the existing UpdateMetrics clock for every boundary. The collection
callback starts during train startup and may see events before epoch start.
Sample GC policy at train start, epoch start and both ends of each batch.
Host call duration includes work other than communication.
"""

import gc
import json
import os
import sys
from array import array
from contextlib import ExitStack
from pathlib import Path
from time import get_clock_info, monotonic_ns
from unittest.mock import patch

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import trainer_gc
else:
    import trainer_gc


def require(ok):
    if not ok:
        raise ValueError("Invalid ZIP trainer GC diagnostic")


def validate(payload, rank):
    """Check one private receipt and return it, retaining all times in ns."""
    require(
        type(rank) is int
        and rank in range(8)
        and type(payload) is dict
        and payload.keys()
        == {"rank", "start", "enabled", "thresholds", "changed", "steps", "gc"}
        and type(payload["rank"]) is int
        and payload["rank"] == rank
        and type(payload["start"]) is int
        and type(payload["enabled"]) is type(payload["changed"]) is bool
        and type(payload["thresholds"]) is list
        and len(payload["thresholds"]) == 3
        and all(type(t) is int and t >= 0 for t in payload["thresholds"])
        and type(payload["steps"]) is list
        and len(payload["steps"]) == 200
    )
    receipt = payload["gc"]
    trainer_gc.validate(receipt, rank)
    previous = payload["start"]
    require(receipt["start"] <= previous)
    for i, row in enumerate(payload["steps"]):
        require(
            type(row) is dict
            and row.keys() == {"step", "sync_in", "sync_out", "end"}
            and all(type(v) is int for v in row.values())
            and row["step"] == 201 + i
            and previous < row["sync_in"] < row["sync_out"] < row["end"]
            and row["end"] == receipt["boundaries"][i]
        )
        previous = row["end"]
    return payload


def run(path, rank, key, directory, metrics, pilot_rank, queue_thread):
    """Nest inside the unchanged receiver callbacks and emit only after success."""
    from scripts.openbind.profiling import receive_rank

    require(
        type(rank) is int
        and rank in range(8)
        and directory.name == f"rank-{rank}"
        and get_clock_info("monotonic").implementation
        == get_clock_info("perf_counter").implementation
    )
    # Avoid retaining extra GC-tracked containers per step while measuring.
    arrivals = array("Q", [0]) * 200
    returns = array("Q", [0]) * 200
    result = {}

    class Metrics(metrics.UpdateMetrics):
        active = None

        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            require(
                not result
                and trainer.current_epoch == 1
                and self.step == trainer.global_step == 200
                and self.cuda
                and self.device.index == rank
                and trainer.global_rank == trainer.local_rank == rank
                and trainer.world_size == 8
            )
            manager = pl_module.grad_manager
            original = manager._sync_and_average_grads

            def observed():
                i = self.active
                require(i is not None and not arrivals[i])
                arrivals[i] = monotonic_ns()
                value = original()
                returns[i] = monotonic_ns()
                return value

            hooks.enter_context(
                patch.object(manager, "_sync_and_average_grads", observed)
            )
            self.policy = gc.isenabled(), gc.get_threshold()
            result.update(
                rank=rank,
                enabled=self.policy[0],
                thresholds=list(self.policy[1]),
                changed=False,
            )
            self.probe = trainer_gc.install(rank)
            hooks.callback(self.probe.remove)

        def check_policy(self):
            if self.policy != (gc.isenabled(), gc.get_threshold()):
                result["changed"] = True

        def on_train_epoch_start(self, trainer, pl_module):
            require("start" not in result and self.step == 200)
            super().on_train_epoch_start(trainer, pl_module)
            result["start"] = round(self.previous * 1e9)
            self.check_policy()

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            require(
                "start" in result
                and self.active is None
                and 0 <= batch_idx < 200
                and trainer.global_step == self.step == 200 + batch_idx
            )
            self.check_policy()
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            self.active = batch_idx

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            require(
                self.active == batch_idx
                and returns[batch_idx]
                and trainer.global_step == 201 + batch_idx
            )
            self.active = None
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            require(self.step == trainer.global_step)
            self.probe.boundary(self.step, round(self.previous * 1e9))
            self.check_policy()
            if self.step == 400:
                result["gc"] = self.probe.finish()

        def on_exception(self, trainer, pl_module, exception):
            hooks.close()
            result.clear()
            super().on_exception(trainer, pl_module, exception)

    with patch.object(metrics, "UpdateMetrics", Metrics), ExitStack() as hooks:
        receive_rank.run(path, rank, key, directory, metrics, pilot_rank, queue_thread)
    require("gc" in result)
    result["steps"] = [
        dict(step=201 + i, sync_in=arrivals[i], sync_out=returns[i], end=end)
        for i, end in enumerate(result["gc"]["boundaries"])
    ]
    data = json.dumps(validate(result, rank), allow_nan=False)
    target = directory / "trainer-gc.json"
    stream = target.open("x")
    try:
        with stream:
            stream.write(data)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import (
        queue_thread,
        receive_rank,
        rerun,
        zip_receive,
        zip_receive_rank,
    )

    plan = json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json").read_bytes())
    zip_receive.validate_plan(plan)
    key = zip_receive_rank.role(os.environ, plan)
    rank = int(os.environ["SLURM_PROCID"])
    require(
        int(os.environ["SLURM_LOCALID"]) == rank
        and int(os.environ["SLURM_JOB_NUM_NODES"]) == 1
        and int(os.environ["SLURM_NTASKS"]) == 8
        and rerun.sha(Path(__file__))
        == plan.get("gc_rank_sha256")
        == rerun.ZIP_GC_RANK_SHA256
        and rerun.sha(Path(trainer_gc.__file__))
        == plan.get("trainer_gc_sha256")
        == rerun.TRAINER_GC_SHA256
        and rerun.sha(Path(zip_receive_rank.__file__)) == rerun.ZIP_RECEIVE_RANK_SHA256
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__))
        == plan["receiver_sha256"]
        == rerun.ZIP_RECEIVER_SHA256
    )
    run(
        Path(sys.argv[1]),
        rank,
        key,
        Path(os.environ["ATTEMPT"]) / f"rank-{rank}",
        metrics,
        pilot_rank,
        queue_thread,
    )
