"""Stage tuned Pairformer retention and layout measurements on one H100.

Use worker-N locally or --submit worker-N for one bounded H100 allocation.
Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB in the campaign,
then pipe the JSON to --validate JOB in the original checkout.
"""

import shutil
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_stack_combo_probe as combo
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-retain"
SOURCE = "retention_768.py"
PARENT = "49723422ce216653e8c2a18d4ffc3c5aefc8a76b923f62a72adf1de53852db53"


def stage(root):
    folder = combo.stage(Path(root))
    require(combo.manifest(folder) == PARENT)
    src, dst = rerun.HERE / SOURCE, folder / SOURCE
    require(
        src.resolve(strict=True) == src and not dst.exists() and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    label = (combo.NAME, NAME, 1)
    extend = (combo.PROBE, combo.PROBE + " " + SOURCE, 1)
    for name, edits in (
        (
            "hopper_probe.sh",
            [label, (combo.PROBE + ")", combo.PROBE + " " + SOURCE + ")", 1)],
        ),
        (
            "hopper.sbatch",
            [label, ("profiling.tpf_stack_combo |", "profiling.retention_768 |", 1)],
        ),
        (
            "hopper_checks.py",
            [
                (combo.NAME, NAME, 2),
                extend,
                ("import tpf_stack_combo\n", "import retention_768\n", 1),
                ("tpf_stack_combo.validate(row)", "retention_768.validate(row)", 1),
            ],
        ),
    ):
        target = folder / name
        replace(target, rerun.sha(target), edits)
    return folder


_runner = combo.stack.build.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
main = _runner.main

if __name__ == "__main__":
    main()
