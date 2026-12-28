"""One clean 16-rank timing arm. Only the queue handoff varies by arm."""

import os
import sys
from pathlib import Path
from unittest.mock import patch


def run(path, worker, receiver, queue, metrics, pilot):
    # Keep all original worker checks, including Slurm rank and campaign
    # identity. Change only the decoder selector seen by worker.training.
    config = worker._config
    attempt, side, rank = original = config(path)
    key = {"baseline": "candidate-sync", "candidate": "candidate-receive"}[side]

    def wide(target):
        if target != path or config(target) != original:
            raise ValueError("Changed decoder role or worker assignment")
        return attempt, "candidate", rank

    with patch.object(worker, "_config", wide):
        receiver.run(path, rank, key, attempt / f"rank-{rank}", metrics, pilot, queue)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import (
        queue_thread,
        receive_rank,
        zip16_receive,
        zip_worker,
    )

    root = Path(os.environ["PAIR_ROOT"])
    zip16_receive.validate_plan(zip16_receive.read(root / "plan.json"))
    zip16_receive.check_rank_files(Path(__file__).parent)
    run(Path(sys.argv[1]), zip_worker, receive_rank, queue_thread, metrics, pilot_rank)
