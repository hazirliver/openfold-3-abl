"""Isolate an attention restore A/B from the two-receiver timing template.

The disposable checkout has a dedicated case, job keys and module names.
The original benchmark and archived source trees are never rewritten.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_slot60 as base
from scripts.openbind.profiling import tpf_slot_pair as pair
from scripts.openbind.profiling import tpf_slot_skip as skip
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PROOF = "ff6e5a521e03987ace198cbb089bd2cadcd9286068cb627cd23087dd033a87cb"
WINDOW = "a2a4cf3b03b220e719eea6b5a71b8daa43b72964e3c5b6d13143d5d296a2fc44"
ADAPTER = "838a5d6403d10ff50ebe185bd715da0048ceb4985d3699745161f1cd078b6ed0"
SCAFFOLD = {
    # SHA-256 then counts of case, module, original and restore job names.
    "rerun.py": (skip.restore.BASE, 4, 8, 0),
    "suite.py": (skip.restore.SUITE, 4, 4, 0),
    "run_pair.sh": (
        "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f",
        5,
        3,
        3,
    ),
    "launch.sh": (
        "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517",
        2,
        8,
        3,
    ),
}
HELPERS = (
    "receive_rank.py",
    "receiver_pair.py",
    "stack_index_pair.py",
    "stack_index_pair_prepare.py",
    "stack_adds_pair.py",
    "stack_adds_pair_prepare.py",
    pair.READER,
    pair.ENTRY,
    "tpf_slot_timing.py",
)


def stage(root):
    folder = base.stage(Path(root))
    for name in HELPERS:
        src = rerun.HERE / name
        require(src.resolve(strict=True) == src and not (folder / name).exists())
        shutil.copy(src, folder / name)
    for key, sha in pair.fields()["slot_files"].items():
        if key != "receiver_pair.py":
            require(rerun.sha(folder / key) == sha)
    for filename, (pin, cases, modules, keys) in SCAFFOLD.items():
        rules = [
            ("stack-head-pair", "tpf-slot-pair", cases),
            ("stack_head_pair", "tpf_slot_pair", modules),
            ("candidate-head-original", pair.KEYS[0], keys),
            ("candidate-head-direct", pair.KEYS[1], keys),
        ]
        if filename == "launch.sh":
            rules.extend(
                [
                    ("candidate-head-", "candidate-slot-", 1),
                    ("projection layout timing job", "attention restore timing job", 1),
                ]
            )
        elif filename == "run_pair.sh":
            rules.append(("Projection timing pair", "Attention restore timing pair", 1))
        elif filename == "rerun.py":
            rules.append(
                ("stock and direct Q/K/V stores", "native and restored attention", 1)
            )
        replace(folder / filename, pin, rules)
    replace(
        folder / "stack_adds_pair_prepare.py",
        ADAPTER,
        [
            ("stack_head_pair", "tpf_slot_pair", 3),
            ("stack-head-pair", "tpf-slot-pair", 1),
            (
                "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6",
                pair.RECEIVER,
                1,
            ),
            (
                '"tpf_slot_pair.py", head.ENTRY)',
                '"tpf_slot_pair.py", head.ENTRY, "tpf_slot_observer.py", '
                '"tpf_slot_timing.py")',
                1,
            ),
            ("rerun.head_files(HERE, True),", "[],", 1),
        ],
    )
    return folder


def verified_window(root=skip.cost.ROOT):
    """Check the old copy-based window independently of any timing decision."""
    skip.prior(root)
    path = root / "tpf-slot-60-skip.json"
    require(
        rerun.sha(root / skip.TRIAL) == PROOF
        and path.is_file()
        and not path.is_symlink()
        and rerun.sha(path) == WINDOW
    )
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    with tempfile.TemporaryDirectory() as tmp:
        skip.validate(skip.stage(Path(tmp) / "check"), data, 9672)
    return data


def prior(root=skip.cost.ROOT):
    from scripts.openbind.profiling import tpf_slot_decision as decision

    require(decision.eligible(verified_window(root), root))


def launch(folder, node, action):
    require(
        re.fullmatch(r"worker-([0-9]|10)", node)
        and action in ("dry", "check", "submit")
    )
    command = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--tpf-slot-pair",
        "--pairs",
        "1",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        node,
    ]
    if action != "dry":
        prior()
        command.append("--" + action)
    subprocess.run(command, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(
            stage(Path(tmp) / "trial"),
            args.node,
            "check" if args.check else "submit" if args.submit else "dry",
        )
