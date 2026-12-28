"""Private synthetic 768-token TPF test for both projection specializations.

Use worker-N for a local rehearsal and --submit worker-N for one 20-minute
H100 job. Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB from the
stage root, then pipe the output through --validate JOB in this checkout.
"""

import shutil
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_trimul_probe as original
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-trimul-joint"
SOURCE = rerun.HERE
EXTRA = ("tpf_trimul_joint.py", "tpf_trimul_input_variant.py")
PROBE = "400405ae146ba5d3ae0536f76c047352accf2630b55f7f89d660bcde416fe298"
MANIFEST_9707 = "e0dbbfc8a3b381e01653a3441407431e2b164a0c36c4351d8ec820ed3bbac9bb"
SHELL = "0c0b3cd4b6fa0aa17b286d72e05d177fffbc152b6798ace143080bf6a4cfe884"
BATCH = "d63c7b916bb65fdbceb3dd3b7be0a7565372b79a66006307c76b60f896bc22a6"
READER = "48d1ccffed3db3a635c824b784392f18ce2d4af8900800611621d7ff477845ea"


def stage(root):
    folder = original.stage(root)
    # Verify the complete single-projection snapshot before adding either file.
    require(original.manifest(folder) == MANIFEST_9707)
    for name in EXTRA:
        src = SOURCE / name
        dst = folder / name
        require(
            src.resolve(strict=True) == src
            and src.is_file()
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    files = (original.FILES, " ".join((original.FILES, *EXTRA)), 1)
    replace(folder / "hopper_probe.sh", SHELL, [(original.NAME, NAME, 1), files])
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [
            (original.NAME, NAME, 1),
            (
                'profiling.tpf_trimul "$scratch"',
                'profiling.tpf_trimul_joint "$scratch"',
                1,
            ),
        ],
    )
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (original.NAME, NAME, 2),
            files,
            ("import tpf_trimul\n", "import tpf_trimul_joint\n", 1),
            ("tpf_trimul.validate(row)", "tpf_trimul_joint.validate(row)", 1),
        ],
    )
    return folder


def _private_runner():
    # Give the original CLI its own namespace. Its checks, manifest generation,
    # submission guards and offline validator run unchanged for the new label.
    src = Path(original.__file__)
    require(src.resolve(strict=True) == src and rerun.sha(src) == PROBE)
    spec = spec_from_file_location("_joint_trimul_probe", src)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.NAME = NAME
    runner.stage = stage
    runner.__doc__ = __doc__
    return runner


_runner = _private_runner()
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate
main = _runner.main

if __name__ == "__main__":
    main()
