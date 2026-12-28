"""Instrument both combined 768 roles without changing the clean experiment.

Run with worker-N to rehearse. Use --check before --submit. These are
diagnostics, including deliberate synchronization for the detailed capture.
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import combined_768 as clean
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

RANK = "e7bca64a5fe2a9beb9af41692099eceded3d51ec5e1071a6c61aa6aca97d91ca"
READER = "c7687569aff4732c90a898046f748a178738089c6db7840d913cfb86a5e64836"
TIMELINE = "afb25f2ec3391b01468f84e8d827af4aca075598eb09d656d3814f7898b9c5b2"
NAME = "training_timeline.py"
HELPERS = "7038dd1c76888a3e2f2bfbe555d98ee636a47876c26b6de2e88dd161093d3f02"
PLAN = "f2eec7eb11422efffc8c79d3ba252c3e451c027ae5c0bcfcae65b878966c3fd7"


def overlay(folder):
    source = rerun.HERE / NAME
    target = folder / NAME
    require(
        source.resolve(strict=True) == source
        and rerun.sha(source) == TIMELINE
        and not target.exists()
        and not target.is_symlink()
    )
    shutil.copyfile(source, target)
    worker = folder / "stack_joint_pair_rank.py"
    anchor = "from time import monotonic_ns"
    call = "    combined_optimizer.run(path, pilot_rank, metrics, dispatch, run, role)"
    replace(
        worker,
        RANK,
        [
            (
                anchor,
                anchor
                + """

if __name__ == "__main__":
    from scripts.openbind.profiling import training_timeline

    training_timeline.profiler(int(os.environ["SLURM_PROCID"]), sys.argv, os.environ)
""",
                1,
            ),
            (
                call,
                """    folder, rank, _ = role(path)
    with training_timeline.instrument(metrics, folder, rank):
    """
                + call,
                1,
            ),
        ],
    )
    replace(
        folder / "stack_joint_pair.py",
        READER,
        [
            (RANK, rerun.sha(worker), 1),
            (
                'rerun.HERE / "combined_optimizer.py"]',
                'rerun.HERE / "combined_optimizer.py", '
                'rerun.HERE / "training_timeline.py"]',
                1,
            ),
            (
                "optimizer_prefix_job=10110,",
                f'''optimizer_prefix_job=10110,
        timeline_sha256="{TIMELINE}",''',
                1,
            ),
            (
                "and rerun.sha(tools / ENTRY) == RANK",
                """and rerun.sha(tools / ENTRY) == RANK
        and rerun.sha(tools / "training_timeline.py") == plan["timeline_sha256"]""",
                1,
            ),
        ],
    )
    return folder


def stage(root):
    return overlay(clean.stage.stage(root))


def prepare(folder, worker):
    with patch.multiple(clean, HELPERS=HELPERS, PLAN=PLAN):
        command, dry, plan = clean.prepare(folder, worker)
    require(plan["timeline_sha256"] == TIMELINE and PLAN != clean.PLAN)
    return command, dry, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        command, dry, _ = prepare(folder, args.node)
        if args.submit or args.check:
            clean.evidence()
            action = "--submit" if args.submit else "--check"
            subprocess.run([*command, action], cwd=folder, check=True)
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
