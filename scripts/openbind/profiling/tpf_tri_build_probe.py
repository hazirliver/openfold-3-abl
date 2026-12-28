"""Rebuild both width-128 extensions twice and attest CUDA text on one H100.

Use worker-N for rehearsal and --submit worker-N for a bounded allocation.
Run --emit through PYTHONPATH=. python3 -BS - results-JOB in the campaign,
then verify its output with --validate JOB locally.
"""

import json
import shutil
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-tri-build"
PROBE = "tpf_tri_build.py"
PIN = "c1b4a36d617c9068f64bd3b335a218dcd817311fe460b512f953a77cb7298504"
SHELL = "0ea41becb1de8f0a017c33b893eaf9aae84de743415b9684b8dfd5b77f8f331b"
BATCH = "80ee12fd4f4e867c4ce5f8289c69cce4bbc2f1af7a2ffff852a2e1ca85595476"
READER = "089fd0ecb9eaacecd0fbc1d87462d162cee1864007150cd1146d49aeee080534"


def stage(root):
    from scripts.openbind.profiling import tpf_tri_build

    proof = (
        rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-trimul-joint-768.json"
    )
    require(proof.resolve(strict=True) == proof)
    data = json.loads(proof.read_bytes(), object_pairs_hook=unique)
    require(data["eligible"] is True and data["manifest_sha256"] == PIN)
    tpf_tri_build.reference(data)
    folder = joint.stage(Path(root))
    require(joint.manifest(folder) == PIN)
    source = rerun.HERE / PROBE
    target = folder / PROBE
    require(
        source.resolve(strict=True) == source
        and not target.exists()
        and not target.is_symlink()
    )
    shutil.copyfile(source, target)
    previous = joint.EXTRA[-1]
    extend = (previous, previous + " " + PROBE, 1)
    replace(folder / "hopper_probe.sh", SHELL, [(joint.NAME, NAME, 1), extend])
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [
            (joint.NAME, NAME, 1),
            (
                'python -B -m scripts.openbind.profiling.tpf_trimul_joint "$scratch"',
                'export OF3_TPF_TRI="$scratch"\n'
                "python -B -m scripts.openbind.profiling.tpf_tri_build",
                1,
            ),
        ],
    )
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (joint.NAME, NAME, 2),
            extend,
            ("import tpf_trimul_joint\n", "import tpf_tri_build\n", 1),
            ("tpf_trimul_joint.validate(row)", "tpf_tri_build.validate(row)", 1),
        ],
    )
    return folder


_runner = joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate

if __name__ == "__main__":
    _runner.main()
