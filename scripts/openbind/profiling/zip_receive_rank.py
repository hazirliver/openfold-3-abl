"""One clean 384-token rank, with the wide decoder enabled on both arms."""

import json
import os
import sys
from pathlib import Path


def role(env, plan):
    """Use identical decoder roles and select only the handoff by job key."""
    from scripts.openbind.profiling.zip_receive import check_order

    check_order(plan)
    root, key = Path(env["PAIR_ROOT"]), env["RUN_KEY"]
    attempt = Path(env["ATTEMPT"])
    roles = {"clean-1": "candidate-sync", "clean-2": "candidate-receive"}
    if not (
        env["MODE"] == "off"
        and env["STOP"] == "400"
        and env["OF3_SHARED_GRAPH_LOOP"] == "1"
        and env["OF3_TRIANGLE_BACKEND"] == "cueq"
        and root.is_absolute()
        and attempt.parent == Path(env["C"]) == root / "candidate"
        and not attempt.is_symlink()
        and key in roles
        and Path(env["OF3_OBSERVE"]) == root / "observations" / f"candidate-{key}"
    ):
        raise ValueError("Wrong clean decoder or receiver role")
    return roles[key]


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import (
        queue_thread,
        receive_rank,
        rerun,
        zip_receive,
    )

    plan = json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json").read_bytes())
    zip_receive.validate_plan(plan)
    key = role(os.environ, plan)
    rank = int(os.environ["SLURM_PROCID"])
    if not (
        rerun.sha(Path(__file__)) == rerun.ZIP_RECEIVE_RANK_SHA256
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
    ):
        raise ValueError("Changed decoder receiver sources")
    receive_rank.run(
        Path(sys.argv[1]),
        rank,
        key,
        Path(os.environ["ATTEMPT"]) / f"rank-{rank}",
        metrics,
        pilot_rank,
        queue_thread,
    )
