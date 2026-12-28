"""Prepare one 384-token comparison with the retained, scheduled reader.

Pass worker-N to rehearse locally, then --check and --submit on an idle
worker. Both jobs request 8 H100s for 45 min each. The control goes first.
"""

import argparse
import re
import sys
from unittest.mock import patch

from scripts.openbind.profiling import rerun, zip_phase_prepare
from scripts.openbind.profiling import zip_index_prefix as prefix
from scripts.openbind.profiling import zip_index_retained as pair
from scripts.openbind.profiling.hopper_checks import require

DRIVER = "e68a662eea532628c841b3916f9f9dd9eef12e0b4e4e729c4b1469c3c25183a0"
PROOF = (
    10056,
    "d53964d7386a717cd99e30cac8d2c416e96bd8842e828933c6c67fb02ad0f311",
)


def qualify():
    require(rerun.sha(rerun.HERE / "rerun.py") == DRIVER)
    require((prefix.JOB, prefix.RECEIPT) == PROOF)
    evidence = prefix.qualified()
    tables, rates = prefix.per_table(evidence)
    require(
        tables == 10581
        and min(rates) > 269.60
        and all(
            p["ns"]["stock"] > p["ns"]["batched"]
            for item in evidence["intervals"]
            for p in item["rounds"]
        )
    )


def launch(worker, action):
    require(
        re.fullmatch(r"worker-([0-9]|10)", worker)
        and action in ("dry", "check", "submit")
    )
    qualify()
    # In this fixed driver, the phase flag selects the post-staging hook
    # after the scheduled pair has passed validation. Use that hook for the
    # clean index overlay only. Neither staged arm records phase clocks.
    args = [
        "rerun.py",
        "S01",
        "--zip-wide-12",
        "--zip-suffix-pair",
        "--zip-suffix-receiver",
        "--zip-suffix-gc",
        "--zip-suffix-phases",
        "--pairs",
        "1",
        "--node",
        worker,
    ]
    if action != "dry":
        args.append("--" + action)
    with (
        patch.object(sys, "argv", args),
        patch.object(zip_phase_prepare, "adapt", side_effect=pair.adapt) as overlay,
    ):
        rerun.main()
        overlay.assert_called_once()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    launch(args.worker, "check" if args.check else "submit" if args.submit else "dry")
