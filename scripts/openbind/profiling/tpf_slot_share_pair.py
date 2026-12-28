"""Stage the verified read-only replay pair after both phase controls pass.

Use an empty disposable copy. The original reader, rank launcher and copied
window threshold remain independent. The two arms use identical delivery and
optimizer settings. Only the trial binds saved buffers on checkpoint replay.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_slot_pair_prepare as base
from scripts.openbind.profiling import tpf_slot_share_screen as screen
from scripts.openbind.profiling import tpf_slot_share_timing as share
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

READER = "5a6bdd9f14b6b9a8ff8489a8a22960df8acc10ffdd79b6df71c62920a27ef0bc"
RANK = "65171ff7c010d62d620533d13e6acf53d2e54c212a9465f1f947d402b7f397b2"
WINDOW = "e3a7fb6d738426d25f83e1a5ee3fc9cb5076160f73570ad87cd82d3d78a04a2c"
SMOKE = (
    9675,
    "repeat-7WNirpO0",
    "smoke",
    "slot-checks.json",
    205,
    "587e89d1f286c612f949e6732737bee35b9561aa7c5ac320b4a92e82440778da",
    "3866ed4426dad961573bc9f3a13acc6d91a9997b368bf1ecaba3175b3bbea06a",
)
PROFILE = (
    9677,
    "repeat-LHkH7hCD",
    "phases",
    "slot-window-checks.json",
    244,
    "b58219cb456fb468cc87dd88a5cfcf0ee0fc548123a22d016b0747e78bbb0f91",
    "63f113f252adfc72b814ff152e840ad71c2a07cb470b3b4574b8e03f836d9989",
)
TIMING = "tpf_slot_timing.py"


def stage(root):
    folder = base.stage(Path(root))
    rank = folder / base.pair.ENTRY
    replace(
        rank,
        base.pair.RANK,
        [('    "copy_count",', '    "copy_count",\n    "storage_rebindings",', 1)],
    )
    require(rerun.sha(rank) == RANK)
    with tempfile.TemporaryDirectory() as tmp:
        probe = share.stage(Path(tmp) / "window")
        share.pins(probe)
        path = folder / TIMING
        replace(
            path,
            base.pair.TIMING,
            [(path.read_text(), (probe / TIMING).read_text(), 1)],
        )
        require(rerun.sha(path) == share.TIMING)
    reader = folder / base.pair.READER
    text = reader.read_text()
    old = text[text.index("DIAGNOSTICS = (") : text.index("def fields():")]
    replace(
        reader,
        READER,
        [
            (old, f"DIAGNOSTICS = {(SMOKE, PROFILE)!r}\n\n\n", 1),
            (base.pair.RANK, RANK, 1),
            (base.pair.TIMING, share.TIMING, 1),
            ("slot_diagnostics=[9668, 9672]", "slot_diagnostics=[9675, 9677]", 1),
            ("and 9672 < original_job", "and 9677 < original_job", 1),
            ("smoke_job=9668,", "smoke_job=9675,", 1),
            ("window_job=9672,", "window_job=9677,", 1),
            (
                "            copy_count=0,",
                "            copy_count=0,\n            storage_rebindings=0,",
                1,
            ),
        ],
    )
    return folder


def prior(root=screen.ROOT):
    share.prior(root)
    data = share._read(root / screen.RESULT, WINDOW)
    share.validate_sources(share.PINS, data, PROFILE[0])
    require(screen.eligible(PROFILE[0], root))


def launch(folder, node, action):
    require(
        re.fullmatch(r"worker-([0-9]|10)", node)
        and action in ("dry", "check", "submit")
        and folder.is_absolute()
        and folder.resolve(strict=True) == folder
        and folder != rerun.HERE
    )
    cmd = [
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
        with tempfile.TemporaryDirectory() as tmp:
            verified = stage(Path(tmp) / "check")
            for name in (
                base.pair.READER,
                base.pair.ENTRY,
                TIMING,
                "stack_adds_pair_prepare.py",
                *base.SCAFFOLD,
            ):
                file = folder / name
                require(
                    file.resolve(strict=True) == file
                    and rerun.sha(file) == rerun.sha(verified / name)
                )
        cmd.append("--" + action)
    subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(
            stage(Path(tmp) / "campaign"),
            args.node,
            "check" if args.check else "submit" if args.submit else "dry",
        )
