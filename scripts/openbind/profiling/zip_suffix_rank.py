"""Select the same synchronous wide decoder for both checkpoint schedules."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_suffix


def run(path, pilot, worker):
    """Validate the real role first. Only the worker's decoder role changes."""
    config = worker._config
    attempt, side, rank = config(path)
    root = attempt.parent.parent
    key = os.environ["RUN_KEY"]
    zip_suffix.require(
        side in zip_suffix.SIDES
        and attempt.parent == root / side
        and key == zip_suffix.KEY
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / f"{side}-{key}",
        "Unexpected checkpoint or decoder role",
    )

    def native(target):
        zip_suffix.require(
            target == path and config(target) == (attempt, side, rank),
            "ZIP worker configuration changed",
        )
        # The native worker counters live in distinct attempt directories.
        return attempt, "candidate", rank

    with patch.object(worker, "_config", native):
        pilot.main(path)


if __name__ == "__main__":
    from scripts.openbind import pilot_rank
    from scripts.openbind.profiling import zip_worker

    plan = zip_suffix.graph.read(Path(os.environ["PAIR_ROOT"]) / "plan.json")
    zip_suffix.validate_plan(plan)
    zip_suffix.require(
        zip_suffix.rerun.sha(Path(__file__)) == plan["suffix_rank_sha256"],
        "Unexpected checkpoint entry point",
    )
    run(Path(sys.argv[1]), pilot_rank, zip_worker)
