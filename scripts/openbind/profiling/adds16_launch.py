"""Rehearse a 20-minute 16-GPU ordered-addition correctness check."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import adds16_proof, adds16_smoke
from scripts.openbind.profiling import index16_launch as base
from scripts.openbind.profiling.hopper_checks import require, unique

HELPERS = "829eaed9d14d7f4b1b8e2ea27cd981a39796b80000f3570ddd57b5e0e06bd0b3"
LAUNCHER = "f46c279e2e55b6b610c471477cab6a2e77509dbd05c8f1f51aff32a533809019"
command = base.command


def stage(root):
    return base.stage_probe(root, adds16_smoke)


def verify(plan):
    adds16_smoke.validate_plan(plan)
    require(
        plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == LAUNCHER
    )


def launch(folder, hosts, action="dry"):
    return base.launch_probe(folder, hosts, action, verify)


def validate(data, job):
    require(type(job) is int and job > 9952)
    base.check_prefix(data, job, base.reference(job), [9367, 9368], {"additions"})
    adds16_proof.validate(data["additions"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs="*")
    group = parser.add_mutually_exclusive_group()
    for option in ("check", "submit"):
        group.add_argument(
            "--" + option, dest="action", action="store_const", const=option
        )
    group.add_argument("--validate", type=int, metavar="JOB")
    args = parser.parse_args()
    if args.validate is not None:
        require(not args.workers)
        report = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(report, allow_nan=False, indent=2))
        return
    require(len(args.workers) == 2)
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "pilot"), args.workers, args.action or "dry")


if __name__ == "__main__":
    main()
