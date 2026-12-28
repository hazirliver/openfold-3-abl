"""Use the same background handoff on both arms of the ordered-index pair."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import (
    queue_thread,
    receive_rank,
    zip_index,
    zip_index_rank,
)


def run(path, pilot, dispatch, worker, metrics):
    """Keep the native decoder and the existing first-batch index observer."""
    root = Path(os.environ["PAIR_ROOT"])
    plan = zip_index.graph.read(root / "plan.json")
    zip_index.validate_plan(plan, receiver=True)
    tools = Path(os.environ["C"]) / "src/scripts/openbind/profiling"
    zip_index.require(
        Path(__file__).resolve() == tools / "zip_index_receiver_rank.py"
        and all(
            Path(m.__file__).resolve().parent == tools
            for m in (queue_thread, receive_rank, zip_index_rank, worker)
        ),
        "Unexpected receiver or decoder import",
    )
    zip_index.check_receiver(tools, plan)

    def receive(target):
        # The index wrapper first verifies the real role, then routes both
        # sides through the candidate decoder. Never change RUN_KEY or C.
        attempt, decoder, rank = worker._config(target)
        zip_index.require(decoder == "candidate", "Expected native ZIP worker")
        receive_rank.run(
            target,
            rank,
            "candidate-receive",
            attempt / f"rank-{rank}",
            metrics,
            pilot,
            queue_thread,
        )

    zip_index_rank.run(path, SimpleNamespace(main=receive), dispatch, worker)


if __name__ == "__main__":
    from scripts.openbind import dispatch, metrics, pilot_rank
    from scripts.openbind.profiling import zip_worker

    run(Path(sys.argv[1]), pilot_rank, dispatch, zip_worker, metrics)
