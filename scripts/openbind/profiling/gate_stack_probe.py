"""Run the two-factor stack probe only after the exact BF16 screen passes.

Use worker-N to rehearse or --submit worker-N to allocate one idle GPU.
Use --emit and --validate JOB as in layout_stack_probe.
"""

import json
import shutil
from pathlib import Path

from scripts.openbind.profiling import bench_report, gate_stack, rerun
from scripts.openbind.profiling import layout_stack_probe as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-gate-stack"
PROOF = "61e59bdde7d7c296b22c93da8968aaba905c4737aa4d8f96a6490edcd89acde8"


def evidence():
    path = rerun.ROOT / "docs/research/profiling/hopper-20261228/precise.json"
    require(path.resolve(strict=True) == path)
    row = json.loads(path.read_bytes(), object_pairs_hook=unique)
    bench_report.validate(row, 10447, PROOF)
    require(row["probe"] == "gate_precise")
    for sample in row["metrics"]["checks"].values():
        require(all(count == 0 for count, _, _ in sample))
    require(row["metrics"]["summary"]["faster"] == [24, 24, 24])
    require(rerun.sha(rerun.HERE / "gate_precise.py") == gate_stack.GATE)


def stage(root):
    evidence()
    folder = base.stage(Path(root))
    names = ("gate_stack.py", "gate_precise.py")
    for name in names:
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    extend = ("layout_stack.py", "layout_stack.py " + " ".join(names), 1)
    label = (base.NAME, NAME, 1)
    for name, edits in (
        ("hopper_probe.sh", [label, extend]),
        (
            "hopper.sbatch",
            [label, ("profiling.layout_stack |", "profiling.gate_stack |", 1)],
        ),
        (
            "hopper_checks.py",
            [
                (base.NAME, NAME, 2),
                extend,
                ("import layout_stack\n", "import gate_stack\n", 1),
                ("layout_stack.validate(row)", "gate_stack.validate(row)", 1),
            ],
        ),
    ):
        dst = folder / name
        replace(dst, rerun.sha(dst), edits)
    return folder


_runner = base.base.combo.stack.build.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
main = _runner.main

if __name__ == "__main__":
    main()
