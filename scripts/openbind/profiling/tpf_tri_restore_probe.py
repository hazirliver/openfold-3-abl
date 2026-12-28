"""Time one private multiplication build and local staging on eight H100s.

Use worker-N for a local rehearsal. Use --submit worker-N on one idle host
for a single 20-minute job. This job uses no training inputs. Pipe --emit to
PYTHONPATH=. python3 -BS - results-JOB in the campaign. Verify the aggregate
with --validate JOB locally, then read it with --report JOB.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import tpf_parallel_restore_probe as parallel
from scripts.openbind.profiling import tpf_tri_clock as clock
from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling import tpf_tri_restore as adapter
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-tri-restore"
PRIOR = "c0a117efca66b3bfdae79540b634c79fb07718f57323afe8a73c1d3b23e87dfa"
SHELL = "0e8cd9bda60496fd19489f92a37eb9b636904cdf1f905e1b028050cf92e6b827"
BATCH = "1ccc0331a0c4469a1e2367498994d46adf5f925aaf53df8574b9a633f7add9f5"
READER = "54e01529d0e029c8abeb9c42250a96471c25dc66ad15775fc03cefb2a28ff12e"


def stage(root):
    """Retain the eight-rank shell and replace only the disposable payload."""
    folder = parallel.stage(Path(root))
    require(parallel.manifest(folder) == PRIOR)
    shell = folder / "hopper_probe.sh"
    (line,) = [s for s in shell.read_text().splitlines() if s.startswith("files=(")]
    start = "files=(hopper.sbatch hopper_checks.py "
    require(line.startswith(start) and line.endswith(")"))
    old_files = line[len(start) : -1]
    build = prefix.calibration
    files = [*build.joint.original.FILES.split(), *build.joint.EXTRA, build.PROBE]
    with tempfile.TemporaryDirectory() as tmp:
        src = build.stage(Path(tmp) / "calibration")
        for name in files:
            target = folder / name
            require(not target.is_symlink())
            if target.exists():
                require(target.read_bytes() == (src / name).read_bytes())
            else:
                shutil.copyfile(src / name, target)
    adapter.adapt(folder, prefix.pins())
    new_files = " ".join([*files, parallel.single.PROBE, parallel.PROBE])
    swap = (old_files, new_files, 1)
    label = (parallel.NAME, NAME, 1)
    replace(shell, SHELL, [label, swap])
    replace(folder / "hopper.sbatch", BATCH, [label])
    replace(folder / "hopper_checks.py", READER, [(parallel.NAME, NAME, 2), swap])
    return folder


_runner = parallel.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate


def budgets():
    margins = []
    for second, stem in ((False, clock.STEM), (True, clock.STEM43)):
        path = clock.clock.ROOT / f"{stem}-clock.json"
        require(path.resolve(strict=True) == path)
        data = json.loads(path.read_bytes(), object_pairs_hook=unique)
        a, b = clock.validate(data, seed43=second)
        # The common non-build offset cancels in the allocation difference.
        margins.append(
            (a["allocation_s"] - a["before_step_s"])
            - (b["allocation_s"] - b["before_step_s"])
        )
    return margins


def report(folder, data, job):
    validate(folder, data, job)
    first, repeat = budgets()
    walls, charges, rows = parallel.costs(data)
    margin = min(first, repeat)
    return "\n".join(
        [
            "# Starting the multiplication extensions on eight H100s",
            "",
            f"[Job {job}](tpf-tri-restore.json) built two private extensions "
            f"in {data['cold_build_s']:.2f} s, verified them in "
            f"{data['cold_verify_s']:.3f} s and staged one shared local copy in "
            f"{data['stage_s']:.3f} s. The CUDA instruction digests matched "
            "the [independent builds](tpf-tri-build-768.json).",
            "",
            "An untimed check verified eight device identities before compilation. "
            "Each timed arm initializes Torch and CUDA in eight fresh processes. "
            "Only the load arm checks and imports the shared files. It also "
            "rechecks the compiled instructions on every rank. All eight import "
            "intervals must overlap. Times are seconds.",
            "",
            "| Pair | First | Init wall | Load wall | Slowest check | Slowest import "
            "| Stage + wall Δ | Screen cost |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"The median wall difference including staging was {median(walls):+.3f} s. "
            "The screen charges staging plus the larger of the wall difference "
            "or the sum of the slowest check and slowest import. "
            f"{sum(c < margin for c in charges)}/3 were below both estimated "
            f"200-update margins of [{first:g} s]({clock.STEM}-clock.md) and "
            f"[{repeat:g} s]({clock.STEM43}-clock.md).",
            "",
            "This test covered local file staging and import within one allocation. "
            "It excluded cross-job trust, file transfer, kernel execution and "
            "training. The job discarded its temporary libraries.",
        ]
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "trial"), data, int(sys.argv[2])))
    else:
        _runner.main()
