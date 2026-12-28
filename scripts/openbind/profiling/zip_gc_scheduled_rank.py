"""Run a bounded collection comparison with background delivery on both arms."""

import os
import sys
from pathlib import Path

from scripts.openbind.profiling import (
    queue_thread,
    receive_rank,
    rerun,
    zip_gc_rank,
    zip_gc_schedule,
    zip_receive,
    zip_receive_rank,
)


def run(path, metrics, pilot):
    env = os.environ
    root = Path(env["PAIR_ROOT"])
    plan = zip_receive.graph.read(root / "plan.json")
    zip_receive.validate_plan(plan)
    zip_receive.check_gc_files(Path(__file__).parent, plan)
    role = zip_receive_rank.role(env, plan)
    rank = int(env["SLURM_PROCID"])
    zip_receive.require(
        type(rank) is int
        and rank in range(8)
        and int(env["SLURM_LOCALID"]) == rank
        and int(env["SLURM_JOB_NUM_NODES"]) == 1
        and int(env["SLURM_NTASKS"]) == 8
        and rerun.sha(Path(__file__)) == plan["gc_schedule_rank_sha256"]
        and rerun.sha(Path(zip_gc_rank.__file__)) == plan["gc_rank_sha256"]
        and rerun.sha(Path(zip_gc_rank.trainer_gc.__file__))
        == plan["trainer_gc_sha256"]
        and rerun.sha(Path(zip_gc_schedule.__file__)) == plan["gc_schedule_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"],
        "Unexpected collection comparison wrapper or rank",
    )
    directory = Path(env["ATTEMPT"]) / f"rank-{rank}"
    scheduled = role == "candidate-receive"
    with zip_gc_schedule.install(metrics, rank, directory, scheduled):
        zip_gc_rank.run(
            path, rank, "candidate-receive", directory, metrics, pilot, queue_thread
        )


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank

    run(Path(sys.argv[1]), metrics, pilot_rank)
