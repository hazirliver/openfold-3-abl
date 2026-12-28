"""Repeat 10008 with one compiler per distinct CPU core on its worker.

Use worker-5 for a rehearsal and --submit worker-5 for one ten-minute job.
Pipe --emit to PYTHONPATH=. python3 -BS - results-JOB in that campaign.
Return the result to --validate JOB and --report JOB via stdin.
"""

import hashlib
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_parallel_build_probe as prior
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-parallel-cores"
PRIOR = "0250a7255f2c15613d82618d0f2349793f43b3ab659edd213b867edd49af85ef"
SOURCE = "72a7b2c5d5cdc6d016ecbf4c7cce93e8b9920fd02aa3ec8ef5944de9a054395f"
CONTROL = "b9be5e2a3f1a920560ba204c4dd3666bc778858abfe713ee1b12a922a2430849"
STAGED = "00a333bf6296871b5781604caacb10ff16bac0227bd9036e044eb72e464693f7"
SNAPSHOT = "aacd73c6cab67b7553eb21bea20ac751851723b00ddb7b4c7fc713cb4441a87a"


def choose(allowed, root=Path("/sys/devices/system/cpu")):
    """Use only the task's own mask and require distinct package/core pairs."""
    require(len(allowed) == 16)
    groups = {}
    for cpu in sorted(allowed):
        folder = root / f"cpu{cpu}" / "topology"
        key = tuple(
            int((folder / name).read_text())
            for name in ("physical_package_id", "core_id")
        )
        require(min(key) >= 0)
        groups.setdefault(key, []).append(cpu)
    require(len(groups) >= 8 and max(map(len, groups.values())) <= 2)
    return [v[0] for v in groups.values()][:8], len(groups)


def bound(fn, spec, zero, slot):
    """On Linux affinity is per thread and is inherited across exec."""
    allowed = os.sched_getaffinity(0)
    require(slot in allowed)
    try:
        os.sched_setaffinity(0, {slot})
        require(os.sched_getaffinity(0) == {slot})
        return fn(spec, zero, slot)
    finally:
        os.sched_setaffinity(0, allowed)


def control():
    from scripts.openbind.profiling import tpf_parallel_budget

    root = tpf_parallel_budget.clocks.clock.ROOT
    path = root / "tpf-parallel-build.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == CONTROL)
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(obj["job_id"] == 10008 and obj["manifest_sha256"] == PRIOR)
    return obj


def stage(root):
    control()
    folder = prior.stage(root)
    require(prior.manifest(folder) == PRIOR)
    label = (prior.NAME, NAME, 1)
    shell = folder / "hopper_probe.sh"
    replace(
        shell,
        rerun.sha(shell),
        [
            label,
            ("[[ $worker =~ ^worker-([0-9]|10)$ ]]", "[[ $worker == worker-5 ]]", 1),
        ],
    )
    batch = folder / "hopper.sbatch"
    replace(
        batch,
        rerun.sha(batch),
        [
            label,
            ("--cpus-per-task=8", "--cpus-per-task=16", 1),
            (
                "python -B -m scripts.openbind.profiling.tpf_parallel_build",
                "srun -N1 -n1 -c16 --kill-on-bad-exit=1 --cpu-bind=cores "
                "python -B -m scripts.openbind.profiling.tpf_parallel_build",
                1,
            ),
        ],
    )
    reader = folder / "hopper_checks.py"
    replace(
        reader,
        rerun.sha(reader),
        [
            (prior.NAME, NAME, 2),
            ("int(job) > 9837", "int(job) > 10008 and worker == 'worker-5'", 1),
        ],
    )
    payload = folder / prior.PROBE
    helpers = inspect.getsource(choose) + "\n" + inspect.getsource(bound)
    replace(
        payload,
        SOURCE,
        [
            ("one eight-CPU wave", "a wave on eight separate cores", 1),
            (
                "def compile_one(spec, zero):",
                helpers + "\ndef compile_one(spec, zero, slot):",
                1,
            ),
            (
                "            status = proc.wait",
                "            require(os.sched_getaffinity(proc.pid)=={slot})\n"
                "            status = proc.wait",
                1,
            ),
            ('"SLURM_CPUS_PER_TASK"] == "8"', '"SLURM_CPUS_PER_TASK"] == "16"', 1),
            (
                "    before = cpu()",
                "    slots, core_count = choose(os.sched_getaffinity(0))\n"
                "    before = cpu()",
                1,
            ),
            (
                "pool.map(compile_one, specs, [start] * 8)",
                "pool.map(bound, [compile_one] * 8, specs, [start] * 8, slots)",
                1,
            ),
            (
                '            "cpu_count",',
                '            "cpu_count","available_cores","checked_affinities",',
                1,
            ),
            (
                '    for name, v in (("version", 2), ("crop", 768), ("cpu_count", 8)):',
                '    require(type(row["available_cores"]) is int and '
                '8 <= row["available_cores"] <= 16)\n'
                '    for name, v in (("version", 3), ("crop", 768), '
                '("cpu_count", 16), ("checked_affinities", 8)):',
                1,
            ),
            (
                "            version=2,",
                "            version=3, available_cores=core_count, "
                "checked_affinities=len(clocks),",
                1,
            ),
            ("            cpu_count=8,", "            cpu_count=16,", 1),
        ],
    )
    return folder


_runner = prior.base.stack.build.joint._private_runner()
_dry, _validate = _runner.manifest, _runner.validate


def manifest(folder, worker="worker-5"):
    guards = (*prior.base.stack.graph.GUARDS, prior.PROBE)
    require(all((folder / n).resolve(strict=True) == folder / n for n in guards))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in guards)
    require(hashlib.sha256(index.encode()).hexdigest() == STAGED)
    require(worker == "worker-5")
    require(_dry(folder, worker) == SNAPSHOT)
    return SNAPSHOT


def validate(folder, data, job):
    require(type(job) is int and job > 10008)
    return _validate(folder, data, job)


_runner.NAME, _runner.stage, _runner.__doc__ = NAME, stage, __doc__
_runner.manifest, _runner.validate = manifest, validate
emit, run, main = _runner.emit, _runner.run, _runner.main


def report(folder, data, job):
    validate(folder, data, job)
    base = control()
    with patch.object(prior, "validate", validate):
        common = prior.report(folder, data, job)
    text = common.replace(
        "tpf-parallel-build.json", "tpf-parallel-cores.json", 1
    ).replace("used eight CPUs", "requested 16 CPUs", 1)
    return text.replace(
        "## Budget for a 200-update allocation",
        "## Comparison with eight allocated CPUs\n\n"
        f"[10008](tpf-parallel-build.md) and {job} ran on the same worker. "
        f"The latter task saw {data['available_cores']} distinct package and core "
        "pairs across 16 allocated threads. The launcher checked a different "
        "single CPU for each compiler process. The earlier job did not record "
        "affinity. These are single trials with different placement policies "
        "and CPU counts. The second used a Slurm step, outside the timer.\n\n"
        f"Compiler wall time changed from {base['wave_s']:.2f} to "
        f"{data['wave_s']:.2f} s. Total time changed from {base['elapsed_s']:.2f} "
        f"to {data['elapsed_s']:.2f} s. The compiler processes used "
        f"{base['cpu_s']:.2f} and {data['cpu_s']:.2f} CPU seconds respectively.\n\n"
        "## Budget for a 200-update allocation",
        1,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "checkout"), data, int(sys.argv[2])))
    else:
        main()
