"""Use identical scheduled collections and background delivery on both arms."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import zip_gc_clean_rank, zip_suffix, zip_suffix_rank


def run(path, pilot, worker, metrics):
    """Preserve the retention role while selecting the same decoder and schedule."""
    root = Path(os.environ["PAIR_ROOT"])
    plan = zip_suffix.graph.read(root / "plan.json")
    zip_suffix.validate_plan(plan, receiver=True)
    tools = Path(os.environ["C"]) / "src/scripts/openbind/profiling"
    rerun = zip_suffix.rerun
    modules = (
        zip_suffix,
        zip_suffix_rank,
        zip_gc_clean_rank,
        zip_gc_clean_rank.queue_thread,
        zip_gc_clean_rank.receive_rank,
        zip_gc_clean_rank.zip_receive,
        zip_gc_clean_rank.zip_receive_rank,
        rerun,
        worker,
    )
    zip_suffix.require(
        Path(__file__).resolve() == tools / "zip_suffix_gc_rank.py"
        and all(Path(m.__file__).resolve().parent == tools for m in modules)
        and plan.get("suffix_gc_sha256") == rerun.sha(Path(__file__))
        and plan.get("suffix_counts_sha256")
        == rerun.GC_COUNTS
        == rerun.sha(Path(zip_gc_clean_rank.__file__)),
        "Unexpected scheduled retention sources",
    )
    zip_suffix.check_receiver(tools, plan)

    def scheduled(target):
        attempt, decoder, rank = worker._config(target)
        zip_suffix.require(decoder == "candidate", "Expected native ZIP worker")
        zip_gc_clean_rank.measure(
            target,
            rank,
            attempt / f"rank-{rank}",
            scheduled=True,
            metrics=metrics,
            pilot=pilot,
        )

    zip_suffix_rank.run(path, SimpleNamespace(main=scheduled), worker)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import zip_worker

    run(Path(sys.argv[1]), pilot_rank, zip_worker, metrics)
