"""Run worker-N to rehearse or --submit worker-N on one idle SM90 GPU.

Use --emit to read a verified job privately. Run --validate JOB on the JSON
response to check the snapshot, matching outputs, RNG and gradient evidence.
"""

import json
import shutil
from pathlib import Path

from scripts.openbind.profiling import rerun, wave_report
from scripts.openbind.profiling import retention_probe as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-layout-stack"
SOURCES = ("layout_stack.py", "projection_store.py", "tpf_wave.py")


def evidence():
    from scripts.openbind.profiling import direct_layout

    path = rerun.ROOT / "docs/research/profiling/hopper-20261228/direct.json"
    require(path.resolve(strict=True) == path)
    row = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(
        row.pop("job") == 10388 and row.pop("manifest") == wave_report.SWEEPS[10388]
    )
    checked = wave_report.validate(row, 10388)
    require(checked["direct_source"] == direct_layout.DIRECT_PIN)
    for arm in ("direct", "direct1024"):
        pair = checked["paired"][arm]
        require(pair["faster"][-1] == 20 and pair["saved_ms"][-1] > 0)


def stage(root):
    evidence()
    folder = base.stage(Path(root))
    for name in SOURCES:
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    extend = (base.SOURCE, " ".join((base.SOURCE, *SOURCES)), 1)
    label = (base.NAME, NAME, 1)
    for name, edits in (
        ("hopper_probe.sh", [label, extend]),
        (
            "hopper.sbatch",
            [label, ("profiling.retention_768 |", "profiling.layout_stack |", 1)],
        ),
        (
            "hopper_checks.py",
            [
                (base.NAME, NAME, 2),
                extend,
                ("import retention_768\n", "import layout_stack\n", 1),
                ("retention_768.validate(row)", "layout_stack.validate(row)", 1),
            ],
        ),
    ):
        target = folder / name
        replace(target, rerun.sha(target), edits)
    return folder


_runner = base.combo.stack.build.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
main = _runner.main

if __name__ == "__main__":
    main()
