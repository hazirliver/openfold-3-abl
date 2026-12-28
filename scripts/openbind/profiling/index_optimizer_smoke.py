"""Rehearse the 9968 indexed and fused prefix with batched optimizer work.

Use worker-N for a dry rehearsal. --check and --submit retain the five-step
one-node launcher. Stream --emit into the private reader before --validate.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_pair as pair
from scripts.openbind.profiling import index_adds_smoke as base
from scripts.openbind.profiling import index_optimizer_receipts as receipts
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "26871bf09335688c69bf1a6a221d624d36c83492b411cdf1bb4e8fc8b9e41906"
SUITE = "93df09ee84044b7c7b19bcf3a42a50bbf9bf0ae757c063f42a505ad9365c27fd"
CORE = "510a1c11a081a4eb839e59f531565177cc78e2cb2a501d214df4cbcdeb479bc4"
PATCH = "b56483585b050ef76ca1bac59d62a0402cd9c92b32ff2ce716f026db46871555"
HELPERS = "5b5a9d57009371b9dbe3ff81cf82171523c3392cbd8cd7cd7f0192701ba171af"


def prior():
    pair.evidence()
    archive = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    for name, digest in (
        (
            "stack-optimizer-768-pair",
            "b52694848686e03119e25f6f3eacbceba866cc95b3e1e390738b14bdb9d93276",
        ),
        (
            "index-adds-768-pair",
            "e2e2a81f45bad131b4869df80920dbc69d95f9cb435290f16d5c748a4aab0ad1",
        ),
        (
            "index-adds-768-clock",
            "b5b6f6a368b84cdb7c5f0829b082c745b1f683ad2ca3e25a8c0c825a5b28800e",
        ),
    ):
        path = archive / (name + ".json")
        require(path.resolve(strict=True) == path and rerun.sha(path) == digest)


def stage(root):
    """Add the existing optimizer changes only to the private 9968 smoke tree."""
    folder = base.stage(root)
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (base.live.CORE, CORE, 1),
            (base.live.PATCH, PATCH, 1),
            (
                "if stack_loop or loop_screen or receiver_loop:",
                "if stack_loop or loop_screen or receiver_loop or stack_index_check:",
                1,
            ),
            (
                "if stack_loop or receiver_loop:",
                "if stack_loop or receiver_loop or stack_index_check:",
                1,
            ),
            (
                "_validate_stack_probe(plan, loop=True)",
                "_validate_stack_probe(plan, loop=True, index=True)",
                1,
            ),
            ("loop=False, index=True)", "loop=True, index=True)", 1),
            (
                "loop=False, adds_check=True, index=True)",
                "loop=True, adds_check=True, index=True)",
                1,
            ),
            (
                "                stack_index_check=True,",
                "                stack_index_check=True, stack_loop=True,",
                2,
            ),
            (
                '            expected["expected_calls"].append(INDEX_CALL)',
                '            expected["changes"].update(STACK_LOOP_CHANGES)\n'
                '            expected["expected_calls"].extend('
                "(CLIP_CALL, INDEX_CALL))",
                1,
            ),
        ],
    )
    replace(
        folder / "suite.py",
        SUITE,
        [
            (
                "and not calls.get(rerun.CLIP_CALL, 0)\n"
                "            and calls.get(rerun.INDEX_CALL, 0) > 0",
                "and calls.get(rerun.CLIP_CALL) == 1\n"
                "            and calls.get(rerun.INDEX_CALL, 0) > 0",
                1,
            )
        ],
    )
    return folder


def launch(folder, node, action="dry"):
    with (
        patch.object(base.live, "CORE", CORE),
        patch.object(base.live, "PATCH", PATCH),
        patch.object(base.live, "HELPERS", HELPERS),
    ):
        base.live.launch(folder, node, action)


def emit():
    with (
        patch.object(base.live, "CORE", CORE),
        patch.object(base.live, "PATCH", PATCH),
        patch.object(base, "HELPERS", HELPERS),
    ):
        reader = base.emit()
    anchor = '    data["additions"] = probe.verify(plan, attempt)'
    require(reader.count(anchor) == 1)
    reader = (
        receipts.emit()
        + "\n\n"
        + reader.replace(anchor, anchor + '\n    data["optimizer"] = verify(attempt)')
    )
    compile(reader, "index-optimizer-smoke", "exec")
    return reader


def validate(data, job):
    require(
        type(job) is int and job > 10007 and type(data) is dict and "optimizer" in data
    )
    base.validate({k: v for k, v in data.items() if k != "optimizer"}, job)
    receipts.validate(data["optimizer"])
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit", "emit"):
        mode.add_argument("--" + key, action="store_true")
    mode.add_argument("--validate", type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None:
        require(args.node is None)
        if args.emit:
            print(emit())
        else:
            data = validate(
                json.load(sys.stdin, object_pairs_hook=unique), args.validate
            )
            print(json.dumps(data, indent=2, allow_nan=False))
        return
    if not args.node:
        cli.error("Expected worker-N")
    prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
