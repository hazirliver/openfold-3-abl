"""Trial-first timing of concurrent TurboPairFormer compilation, seed 42.

Use worker-N to rehearse both jobs. Pass --check before --submit. For the
timing reader use --emit locally and pass ORIGINAL_JOB TILES_JOB to the
private interpreter. Use --validate ORIGINAL_JOB TILES_JOB back here.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_check as metrics
from scripts.openbind.profiling import tpf_dual_pair as previous
from scripts.openbind.profiling import tpf_overlap_timing as audit
from scripts.openbind.profiling.hopper_checks import expect, require, unique
from scripts.openbind.profiling.tpf_overlap_stage import stage

PLAN = "3159e2b0aeda99d0bdffbf1043829aef4de8ca531bcc5b0146b5e23ff454eec2"
HELPERS = "74bb99b92955143c6e5d1ff40711753b749d7e2313b6c17effbc54beed2cf8c6"
PREBUILD = "f80282305e254c7185f5fde848c9fa1202be3f8e2a57e0e20e5dfb5485a85a1f"
REFERENCE = "9cfaa900de5a1e080b66749555d9c21f78fb04f5833e2a15d59bbfaa2279b6d8"
ROLES = ("original", "tiles")


def prepare(folder, node):
    with patch.multiple(previous, PLAN=PLAN, HELPERS=HELPERS):
        return previous._prepare(folder, node)


def snapshot(*, with_reader=False):
    with tempfile.TemporaryDirectory() as tmp:
        folder, prebuild = stage(Path(tmp) / "pair")
        require(prebuild == PREBUILD)
        _, _, plan = prepare(folder, "worker-0")
        pins = dict(
            plan=PLAN, helpers=HELPERS, text=plan["tpf_joint_text"], prebuild=prebuild
        )
        if with_reader:
            reader = "stack_joint_pair.py"
            pins["files"] = {reader: metrics.rerun.sha(folder / reader)}
        return pins


def validate(data, jobs):
    """Bind the identical workload and call counts to the 9812/9811 comparison."""
    previous.validate(data, jobs)
    require(10042 < jobs[1] < jobs[0] < 10**9)
    path = metrics.card.ROOT / "tpf-dual-768-pair.json"
    require(path.resolve(strict=True) == path and metrics.rerun.sha(path) == REFERENCE)
    schema = metrics.card.read(path)
    previous.validate(schema, (9812, 9811))
    for role, job in zip(ROLES, jobs, strict=True):
        old = schema[role]
        row = schema[role] = metrics._measurements(old)
        row.update(job=job, timed_valid_tokens=810930, coverage=old["coverage"])
        for k in ("step", "lr", "model_entries", "adam_slots"):
            row["checkpoint"][k] = old["checkpoint"][k]
        row["power"].update(limit_w=700, updates=1440)
        row["preclip"].update(count=1600, threshold=10)
    schema["comparison"] = metrics._measurements(schema["comparison"])
    expect(data, schema)
    return metrics.validate_metrics(data, jobs, ROLES)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--validate", nargs=2, type=int, metavar=("ORIGINAL", "TILES"))
    args = cli.parse_args()
    if bool(args.node) == bool(args.emit or args.validate):
        cli.error("Pass worker-N only for rehearsal, check or submit")
    if args.validate:
        data = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(data, args.validate), indent=2, allow_nan=False))
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder, prebuild = stage(Path(tmp) / "pair")
        require(prebuild == PREBUILD)
        command, dry, _ = prepare(folder, args.node or "worker-0")
        if args.emit:
            print((folder / "stack_joint_pair.py").read_text(), end="")
            return
        previous.prior()
        audit.prior()
        if args.check or args.submit:
            subprocess.run(
                [*command, "--submit" if args.submit else "--check"],
                cwd=folder,
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
