"""Time the 12-update schedule with normal delivery and no GC callbacks.

Both arms pay for a warmup drain and two final drains. The new measurements
are counts only, collected at the same points in both arms. Keep the original
automatic GC thresholds and leave the process-wide collector enabled.
"""

import gc
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    queue_thread,
    receive_rank,
    rerun,
    zip_receive,
    zip_receive_rank,
)

POINTS = range(220, 401, 12)
THRESHOLDS = (2000, 10, 10)
require = receive_rank.require


def count(step, scheduled):
    return 2 if step == 400 else int(step == 220 or scheduled)


def validate(data, rank, scheduled):
    require(
        type(rank) is int
        and rank in range(8)
        and type(scheduled) is bool
        and type(data) is dict
        and data.keys() == {"rank", "scheduled", "thresholds", "counts"}
        and type(data["rank"]) is int
        and data["rank"] == rank
        and data["scheduled"] is scheduled
        and data["thresholds"] == list(THRESHOLDS)
        and all(type(n) is int for n in data["thresholds"])
        and type(data["counts"]) is list
        and len(data["counts"]) == len(POINTS)
    )
    for step, row in zip(POINTS, data["counts"], strict=True):
        require(
            type(row) is list
            and len(row) == count(step, scheduled) + 2
            and all(type(n) is int and n >= 0 for n in row)
            and row[0] == step
        )
    totals = [row[1] for row in data["counts"]]
    # The number of gen-2 collections includes both explicit and automatic.
    require(
        all(
            y - x >= len(row) - 2
            for x, y, row in zip(
                totals[:-1], totals[1:], data["counts"][1:], strict=True
            )
        )
    )
    return dict(
        explicit=sum(len(row) - 2 for row in data["counts"][1:]),
        total=totals[-1] - totals[0],
        residual=data["counts"][-1][-1],
    )


def measure(path, rank, directory, scheduled, metrics, pilot):
    rows = []

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = trainer.global_step
            require(step == self.step + 1 == batch_idx + 201)
            if step in POINTS:
                require(gc.isenabled() and gc.get_threshold() == THRESHOLDS)
                counts = [gc.collect(2) for _ in range(count(step, scheduled))]
                require(not gc.garbage)
                rows.append([step, gc.get_stats()[2]["collections"], *counts])
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    with patch.object(metrics, "UpdateMetrics", Metrics):
        receive_rank.run(
            path, rank, "candidate-receive", directory, metrics, pilot, queue_thread
        )
    data = dict(
        rank=rank, scheduled=scheduled, thresholds=list(THRESHOLDS), counts=rows
    )
    validate(data, rank, scheduled)
    with (directory / "gc-counts.json").open("x") as stream:
        json.dump(data, stream)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank

    env = os.environ
    plan = zip_receive.graph.read(Path(env["PAIR_ROOT"]) / "plan.json")
    zip_receive.validate_plan(plan)
    zip_receive.check_gc_files(Path(__file__).parent, plan)
    role = zip_receive_rank.role(env, plan)
    rank = int(env["SLURM_PROCID"])
    require(
        rank == int(env["SLURM_LOCALID"])
        and int(env["SLURM_NTASKS"]) == 8
        and int(env["SLURM_JOB_NUM_NODES"]) == 1
        and rerun.sha(Path(__file__)) == plan["gc_counts_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(zip_receive_rank.__file__)) == rerun.ZIP_RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
    )
    measure(
        Path(sys.argv[1]),
        rank,
        Path(env["ATTEMPT"]) / f"rank-{rank}",
        role == "candidate-receive",
        metrics,
        pilot_rank,
    )
