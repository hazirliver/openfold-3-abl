"""Run synchronous wide ZIP on both sides of one cuEq normalization pair."""

import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_norm


def run(path, pilot, dispatch, worker):
    """Check the actual campaign side before selecting the common decoder."""
    config = worker._config
    attempt, side, rank = config(path)
    root = attempt.parent.parent
    key = os.environ["RUN_KEY"]
    zip_norm.require(
        side in zip_norm.SIDES
        and attempt.parent == root / side
        and key == zip_norm.KEY
        and Path(os.environ["OF3_OBSERVE"]) == root / "observations" / f"{side}-{key}",
        "Unexpected normalization or decoder role",
    )

    def native(target):
        zip_norm.require(
            target == path and config(target) == (attempt, side, rank),
            "ZIP worker configuration changed",
        )
        # This field selects native ZIP and names its counters. The two
        # attempts retain distinct paths, even with the same decoder role.
        return attempt, "candidate", rank

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module = import_module(zip_norm.rerun.NORM_CALL.split(":")[0])
            candidate = side == "candidate"
            zip_norm.require(
                trainer.is_global_zero == (rank == 0)
                and hasattr(module, "_PairLayerNorm") == candidate,
                "Unexpected normalization implementation or rank",
            )
            if trainer.is_global_zero and candidate:
                # Shared plan calls run on stock too. Add only the two
                # treatment hooks here. DispatchCounts closes them on batch 0.
                cls = module._PairLayerNorm
                for call in zip_norm.CALLS:
                    self._instrument(cls, call.rsplit(".", 1)[1], call)
                    self.expected.append(call)

    with (
        patch.object(worker, "_config", native),
        patch.object(dispatch, "DispatchCounts", Counts),
    ):
        pilot.main(path)


if __name__ == "__main__":
    from scripts.openbind import dispatch, pilot_rank
    from scripts.openbind.profiling import zip_worker

    plan = zip_norm.graph.read(Path(os.environ["PAIR_ROOT"]) / "plan.json")
    zip_norm.validate_plan(plan)
    zip_norm.require(
        zip_norm.rerun.sha(Path(__file__)) == plan["norm_rank_sha256"],
        "Unexpected normalization entry point",
    )
    run(Path(sys.argv[1]), pilot_rank, dispatch, zip_worker)
