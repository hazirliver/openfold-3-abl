"""Use the same background handoff on both arms of the retention pair."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import (
    queue_thread,
    receive_rank,
    zip_suffix,
    zip_suffix_rank,
)


def run(path, pilot, worker, metrics):
    """Retain the suffix entry's role checks and candidate decoder on both sides."""
    root = Path(os.environ["PAIR_ROOT"])
    plan = zip_suffix.graph.read(root / "plan.json")
    zip_suffix.validate_plan(plan, receiver=True)
    tools = Path(os.environ["C"]) / "src/scripts/openbind/profiling"
    zip_suffix.require(
        Path(__file__).resolve() == tools / "zip_suffix_receiver_rank.py"
        and all(
            Path(m.__file__).resolve().parent == tools
            for m in (queue_thread, receive_rank, zip_suffix_rank, worker)
        ),
        "Unexpected receiver or decoder import",
    )
    zip_suffix.check_receiver(tools, plan)

    def receive(target):
        attempt, decoder, rank = worker._config(target)
        zip_suffix.require(decoder == "candidate", "Expected native ZIP worker")
        receive_rank.run(
            target,
            rank,
            "candidate-receive",
            attempt / f"rank-{rank}",
            metrics,
            pilot,
            queue_thread,
        )

    zip_suffix_rank.run(path, SimpleNamespace(main=receive), worker)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import zip_worker

    run(Path(sys.argv[1]), pilot_rank, zip_worker, metrics)
