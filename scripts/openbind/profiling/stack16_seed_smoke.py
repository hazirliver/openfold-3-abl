"""Rehearse five 2×8 seed-43 updates at 768 tokens in an isolated copy.

The reader checks the 384-token parent and schedule, then verifies each
height against the independent 768-token CPU draws from 9673.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling import stack16_seed_audit as audit
from scripts.openbind.profiling import stack16_seed_reader as reader
from scripts.openbind.profiling import stack_seed_evidence as evidence
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

ORIGINAL = {
    "rerun.py": "e68a662eea532628c841b3916f9f9dd9eef12e0b4e4e729c4b1469c3c25183a0",
    "run_pair.sh": "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f",
    "launch.sh": "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517",
    "prefix.py": "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4",
    "suite.py": "93df09ee84044b7c7b19bcf3a42a50bbf9bf0ae757c063f42a505ad9365c27fd",
}
PILOT = rerun.ROOT / "docs/research/profiling/hopper-20261225/stack16-seed43-audit.json"
PROJECTED = evidence.project(evidence._ARCHIVE)


def _changes():
    # Keep the seed-42 requirements outside the 2 x 8 compiled case.
    seed_arg = "or args.train_seed != 42"
    isolated = "or args.train_seed != (43 if args.stack16 else 42)"
    workload = seed_arg + "\n        or not valid_stack_layout"
    parent = "  if (os.environ['PARENT'] != 'parent-native-384-8433'"
    check = """    if plan.get("stack16"):
        require(
            stack and arm == "candidate" and plan.get("train_seed") == 43
            and all(type(v) is int for v in calls.values())
            and calls == EXPECTED,
            "Unexpected seed-43 first batch",
        )
""".replace("EXPECTED", repr(PROJECTED))
    return {
        "rerun.py": [
            (rerun.GRAPH_REFERENCE, audit.REFERENCE, 1),
            (rerun.GRAPH_REFERENCE_SHA256, audit.PINS[1][0], 1),
            ("for job 9007", "for job 9130", 2),
            (
                '"$STAGE/audit-8431" if args.stack16',
                '"$STAGE/audit-8502" if args.stack16',
                1,
            ),
            (
                "stack16=True,\n            nodes=2,\n"
                "            parent_job=8433,\n            audit_job=8432,",
                "stack16=True,\n            train_seed=43,\n            nodes=2,\n"
                "            parent_job=8529,\n            audit_job=9673,",
                1,
            ),
            (
                "or args.parent_job != 8433\n        or args.audit_job != 8432",
                "or args.parent_job != 8529\n        or args.audit_job != 9673",
                1,
            ),
            ("8433 and audit 8432", "8529 and audit 9673", 1),
            (
                "audit 8432 and a sixteen-rank continuation of 8433",
                "audit 9673 and a sixteen-rank continuation of 8529",
                1,
            ),
            (workload, workload.replace(seed_arg, isolated), 2),
            (
                seed_arg + "\n        or not args.reduce_memory",
                isolated + "\n        or not args.reduce_memory",
                1,
            ),
        ],
        "run_pair.sh": [
            (parent, parent.replace("8433", "8529"), 1),
            ("'audit-8432'", "'audit-9673'", 1),
        ],
        "launch.sh": [
            (
                "$OF3_NODES:$OF3_PER_NODE == 2:8 && $OF3_TRAIN_SEED == 42",
                "$OF3_NODES:$OF3_PER_NODE == 2:8 && $OF3_TRAIN_SEED == 43",
                1,
            ),
        ],
        "prefix.py": [
            ('audit == stage / "audit-8432"', 'audit == stage / "audit-9673"', 1),
            (
                '("parent-native-384-8433" if scale',
                '("parent-native-384-8529" if scale',
                1,
            ),
            (
                'os.getenv("OF3_TRAIN_SEED") == "42"',
                'os.getenv("OF3_TRAIN_SEED") == ("43" if scale else "42")',
                1,
            ),
        ],
        "suite.py": [
            ("    if norm or bias:\n", check + "    if norm or bias:\n", 1),
            (
                "(468 if key == variant and active else 0)",
                '((780 if plan.get("stack16") else 468) '
                "if key == variant and active else 0)",
                1,
            ),
            (
                "(492 if active else 0)",
                '((804 if plan.get("stack16") else 492) if active else 0)',
                1,
            ),
            (
                'calls.get("turbo_trimul") == 360',
                'calls.get("turbo_trimul") == (600 if plan.get("stack16") else 360)',
                1,
            ),
        ],
    }


def stage(root):
    folder = tpf_slot60.checkout(Path(root))
    src = rerun.HERE / "stack16.py"
    require(src.resolve(strict=True) == src and not (folder / src.name).exists())
    shutil.copyfile(src, folder / src.name)
    reader.adapt(folder / src.name)
    for name, rules in _changes().items():
        replace(folder / name, ORIGINAL[name], rules)
    return folder


def launch(folder, nodes, action, receipt=PILOT):
    require(
        len(nodes) == 2
        and len(set(nodes)) == 2
        and all(re.fullmatch(r"worker-([0-9]|10)", n) for n in nodes)
        and action in ("dry", "check", "submit")
    )
    cmd = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--stack-16",
        "--candidate-smoke",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "8",
        "--crop",
        "768",
        "--node",
        ",".join(nodes),
        "--train-seed",
        "43",
        "--parent-job",
        "8529",
        "--audit-job",
        "9673",
    ]
    if action != "dry":
        require(receipt.resolve(strict=True) == receipt and receipt.is_file())
        audit.validate(json.loads(receipt.read_bytes(), object_pairs_hook=unique), 9673)
        cmd.append("--" + action)
    subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("nodes", nargs=2)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(
            stage(Path(tmp) / "smoke"),
            args.nodes,
            "check" if args.check else "submit" if args.submit else "dry",
        )
