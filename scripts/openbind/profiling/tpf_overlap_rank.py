"""Adapt only a private seed-42 dual timing checkout for concurrent startup."""

import os
import shutil

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_concurrent_build as build
from scripts.openbind.profiling import tpf_dual_stage as dual
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

FILES = (*build.FILES, "tpf_concurrent_gate.py")
RANK = "27eae6a8b26d6fcaccfad6ce59d1c18b7f542e8dda350e170c1e3813ea97b0b5"
BUILD = "2f7cd14e9201613712e8a274c7acb9865a9576ccbcd313c64ee77cda74652dc7"
GATE = "19920b6549c99c28af6dca5fc43e6ab7476cf291d0c99702cdeba8ade7730bc8"


def _startup(folder):
    """Keep the verified payload and the 360-second builder deadline."""
    require(build.stage(folder) == build.FILES)
    gate = folder / FILES[-1]
    shutil.copyfile(build._file(rerun.HERE / gate.name), gate)
    common = [
        ('"candidate-smoke"', '"candidate-joint-tiles"', 1),
        (
            'os.environ["STOP"] == "205"',
            '''os.environ["STOP"] == "400"
        and os.environ["MODE"] == "off"
        and os.environ["OF3_TRAIN_SEED"] == "42"''',
            1,
        ),
    ]
    # These three new helpers have their own manifest entries. The original
    # joint bundle still authenticates the 9799 replay and library sources.
    validate = """from scripts.openbind.profiling import stack_joint_pair
    stack_joint_pair.validate_plan(plan)
    rerun.tpf_joint_files(rerun.HERE)"""
    replace(
        folder / FILES[0],
        BUILD,
        [
            *common,
            ("9799 shadow rehearsal", "dual timing trial", 1),
            ("        and set(FILES) <= set(rerun.TPF_JOINT_FILES)\n", "", 1),
            ("rerun.validate_tpf_joint(plan)", validate, 1),
        ],
    )
    replace(
        gate,
        GATE,
        [
            *common,
            ("9799 shadow prefix", "dual timing trial", 1),
            ('MODES = ("serial", "concurrent")', 'MODES = ("concurrent",)', 1),
            (
                'exec bash "$ATTEMPT/tools/rank.sh"',
                f"exec python scripts/openbind/profiling/{dual.pair.ENTRY}",
                1,
            ),
            ("        and Path(__file__).name in rerun.TPF_JOINT_FILES\n", "", 1),
            (
                'rerun.validate_tpf_joint(build._read(base.parent / "plan.json"))',
                'plan = build._read(base.parent / "plan.json")\n    ' + validate,
                1,
            ),
        ],
    )


_ENTRY = """
from time import monotonic_ns

if __name__ == "__main__" and os.environ.get("RUN_KEY") == "candidate-joint-tiles":
    rank_entry = monotonic_ns()
    rank_cpus = os.sched_getaffinity(0)
"""
_EPOCH = """
        def on_train_epoch_start(self, trainer, pl_module):
            nonlocal startup
            from scripts.openbind.profiling import tpf_concurrent_gate as gate

            _require(startup is None and not rows and tracker is None)
            startup = gate.wait(trainer, rank, rank_entry, rank_cpus)
            super().on_train_epoch_start(trainer, pl_module)
"""


def _rank(path):
    # Never read the private libraries or their receipt during publication.
    # gate.wait verifies both after the atomic rename and before epoch timing.
    guard = (
        dual._BIND.split("    else:")[0]
        + """    else:
        _require(env.get("OF3_TPF_JOINT"))
    return folder, rank, mode"""
    )
    metrics = "    class Metrics(metrics.UpdateMetrics):\n"
    install = (
        "            tracker = timing.install(pl_module.model, "
        'crop=768, joint=mode == "tiles")'
    )
    save = '    with (directory / "joint-counts.json").open("x") as stream:'
    replace(
        path,
        RANK,
        [
            ("import sys\n", "import sys\n" + _ENTRY, 1),
            (
                "    from scripts.openbind.profiling import tpf_joint_build as build\n",
                "",
                1,
            ),
            (dual._BIND, guard, 1),
            ("    rows = []", "    startup = None\n    rows = []", 1),
            (metrics, metrics + _EPOCH + "\n", 1),
            (
                install,
                """            _require(startup is not None)
            if batch_idx == 0:
                startup["install"] = monotonic_ns()
"""
                + install
                + """
            if batch_idx == 0:
                startup["installed"] = monotonic_ns()""",
                1,
            ),
            (
                save,
                """    with (directory / "startup.json").open("x") as stream:
        json.dump(startup, stream, allow_nan=False)
"""
                + save,
                1,
            ),
        ],
    )


def adapt(folder):
    """Return the extra helper names. Rebind the staged rank hash in the reader."""
    path = folder / dual.pair.ENTRY
    require(
        folder.resolve(strict=True) == folder
        and not folder.is_relative_to(rerun.HERE)
        and rerun.sha(build._file(path)) == RANK
        and path.stat().st_nlink == 1
        and not any(os.path.lexists(folder / name) for name in FILES)
    )
    _startup(folder)
    _rank(path)
    return FILES
