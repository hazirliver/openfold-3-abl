"""Reverse the order of the seed-42 9725/9726 indexing benchmark.

Rehearse with worker-N. Use --check or --submit on one idle worker after
checking existing submissions. Read the finished pair with the campaign's
stack_index_pair and pipe through --validate CONTROL INDEXED in role order.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_batch_pair as trial
from scripts.openbind.profiling import index_batch_quality as original
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

LAUNCH = "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517"
REPORT = "94acc8102d4f4bf4351a721003dc62a75c7137bb2fa6726e46a014e916901806"
HELPERS = "015a1c1f0277a3d194a9164443a46df015764e90d7758f1c8e29100756fb72b7"
PLAN = "f0bf51f0c478a1006f9ad6e3954ccf516e30364f8d6ed89d8a76f60a00d48e5b"


def _plan(dry, pin):
    row, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    digest = hashlib.sha256((json.dumps(row, indent=2) + "\n").encode()).hexdigest()
    require(digest == pin)
    return row


def stage(root):
    """Replace only private order checks. Leave both measured cores intact."""
    folder = trial.stage(root)
    _, dry = trial.launch(folder, "worker-6")
    _plan(dry, original.PLAN)
    replace(
        folder / trial.READER,
        trial.REPORT,
        [
            ("for key in KEYS],", "for key in reversed(KEYS)],", 1),
            ("9723 < jobs[0] < jobs[1]", "9872 < jobs[1] < jobs[0]", 1),
            (
                "zip(KEYS, jobs, strict=True)",
                "zip(KEYS[::-1], jobs[::-1], strict=True)",
                2,
            ),
            ("in control then indexed order", "in indexed then control order", 1),
            (
                "if current and key == KEYS[0]:\n            return",
                "if current and key == KEYS[1]:\n            return\n"
                "    arms.reverse()",
                1,
            ),
            ("extract(root, *jobs, pending=", "extract(root, *jobs[::-1], pending=", 1),
        ],
    )
    order = "candidate-{} && -z ${{AFTER_OK:-}} || $RUN_KEY == candidate-{}"
    replace(
        folder / "launch.sh",
        LAUNCH,
        [(order.format("control", "index"), order.format("index", "control"), 1)],
    )
    require(trial.rerun.sha(folder / trial.READER) == REPORT)
    return folder


def launch(folder, node):
    cmd = trial.live.command(folder, node)
    i = cmd.index("--candidate-smoke")
    require(cmd[i + 1] == "--stack-index-check")
    cmd[i : i + 2] = ["--stack-index-pair", "--pairs", "1"]
    dry = subprocess.check_output(cmd, cwd=folder.parents[2], text=True)
    plan = _plan(dry, PLAN)
    require(
        plan["jobs"]
        == [
            ["candidate", "candidate-index", "off"],
            ["baseline", "candidate-control", "off"],
        ]
        and plan["manifests"]
        == {
            "baseline/core": trial.rerun.PHASE_CORE,
            "candidate/core": trial.live.CORE,
            "baseline/helpers": HELPERS,
            "candidate/helpers": HELPERS,
        }
        and plan["patch_sha256"] == trial.PATCH
        and plan["stack_index_rank_sha256"] == trial.ENTRY
        and plan["index_verifier_sha256"] == trial.live.VERIFIER
        and plan["train_seed"] == 42
        and plan["stop"] == 400
        and [
            s
            for s in dry.splitlines()
            if s.startswith(("baseline candidate-", "candidate candidate-"))
        ]
        == ["candidate candidate-index 100", "baseline candidate-control 101"]
    )
    return cmd, dry


def validate(data, jobs):
    require(
        len(jobs) == 2
        and all(type(v) is int for v in jobs)
        and 9872 < jobs[1] < jobs[0]
    )
    return trial._validate_roles(data, jobs, seed43=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--validate", type=int, nargs=2)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if bool(args.node) == bool(args.validate):
        cli.error("Expected one worker or --validate CONTROL INDEXED")
    if args.validate:
        data = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(data, args.validate), allow_nan=False, indent=2))
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        cmd, dry = launch(folder, args.node)
        if args.check or args.submit:
            trial.prior()
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
