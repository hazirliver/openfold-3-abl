"""Keep native ZIP decoding and synchronous receipt fixed on both clean arms."""

import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_index


def run(path, pilot, dispatch, worker):
    """Validate the real campaign before selecting the worker's decoder role."""
    config = worker._config
    attempt, side, rank = config(path)
    root = attempt.parent.parent
    key = os.environ["RUN_KEY"]
    zip_index.require(
        side in zip_index.SIDES
        and attempt.parent == root / side
        and key == zip_index.KEY
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / f"{side}-{key}",
        "Unexpected index or decoder role",
    )

    def native(target):
        zip_index.require(
            target == path and config(target) == (attempt, side, rank),
            "ZIP worker configuration changed",
        )
        # zip_replay uses this field both to activate the native decoder and
        # to name its counters. The two attempts have separate directories.
        return attempt, "candidate", rank

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module, name = zip_index.CALL.split(":")
            source = import_module(module)
            zip_index.require(
                hasattr(source, name) == (side == "candidate"),
                "Unexpected index implementation",
            )
            if trainer.is_global_zero and side == "candidate":
                # The existing callback removes all hooks after the first batch.
                self._instrument(source, name, zip_index.CALL)
                self.expected.append(zip_index.CALL)

    with (
        patch.object(worker, "_config", native),
        patch.object(dispatch, "DispatchCounts", Counts),
    ):
        pilot.main(path)


if __name__ == "__main__":
    from scripts.openbind import dispatch, pilot_rank
    from scripts.openbind.profiling import zip_worker

    plan = zip_index.graph.read(Path(os.environ["PAIR_ROOT"]) / "plan.json")
    zip_index.validate_plan(plan)
    zip_index.require(
        zip_index.rerun.sha(Path(__file__)) == plan["index_rank_sha256"],
        "Unexpected index entry point",
    )
    run(Path(sys.argv[1]), pilot_rank, dispatch, zip_worker)
