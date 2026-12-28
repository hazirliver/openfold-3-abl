"""Check completed Hopper binaries while the remaining compilers run.

Rehearse with worker-5 or use --submit worker-5 for one ten-minute build.
Pipe --emit to PYTHONPATH=. python3 -BS - results-JOB in that campaign.
Return the result to --validate JOB and --report JOB via stdin.
"""

import hashlib
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_parallel_budget as budget
from scripts.openbind.profiling import tpf_parallel_cores_probe as prior
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-parallel-pipeline"
PRIOR = "aacd73c6cab67b7553eb21bea20ac751851723b00ddb7b4c7fc713cb4441a87a"
SOURCE = "21e467d3c4be956c0eff9051bc87b7320116178f5d9df15f09541806472eb906"
CONTROL = "028dc8c465ed6880bc51a44bc61dee8352a8769218353a83b93fc2840655e521"
STAGED = "40af6173e86c884c4fca83e9857b98faa84b096ef6b321f266aada08978cc7b2"
SNAPSHOT = "f8390a4aa836b43b310a4bc45b6a1ae09b66d76e4ef3c5b6cd6976c76136841d"
PROBE = prior.prior.PROBE


def timed_check(fn, start, checks):
    """Time the original scanner, including its CUDA and tool calls."""

    def checked(*args, **kwargs):
        begin = perf_counter() - start
        result = fn(*args, **kwargs)
        checks.append(dict(start_s=begin, end_s=perf_counter() - start))
        return result

    return checked


def timeline(row):
    """All times are relative to pool entry. The scanners run serially."""
    calls = row["commands"]
    wave = row["wave_s"]
    require(wave == max(c["end_s"] for c in calls))
    checks = row["inspections"]
    require(type(checks) is list and len(checks) == 8)
    # Each builder checks both replicas of its first role, then its second.
    order = [
        (k, i) for k in ("input", "output", "forward", "backward") for i in range(2)
    ]
    finished = {(c["role"], c["copy"]): c["end_s"] for c in calls}
    end = duration = covered = 0.0
    for key, check in zip(order, checks, strict=True):
        require(type(check) is dict and check.keys() == {"start_s", "end_s"})
        a, b = check["start_s"], check["end_s"]
        require(type(a) is type(b) is float and math.isfinite(b))
        require(max(end, finished[key]) <= a < b <= wave + row["publish_s"])
        end = b
        duration += b - a
        covered += max(0.0, min(b, wave) - a)
    return duration, covered


# The same main thread owns CUDA, module patches and stderr redirection.
# Compiler threads use only their own scratch, command and log.
PIPELINE = """    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [
            pool.submit(bound, compile_one, spec, start, slot)
            for spec, slot in zip(specs, slots, strict=True)
        ]
        receipts, checks = {}, []
        for builder, pins in reversed(BUILDERS):
            folder = root / next(iter(pins))
            folder.mkdir(mode=0o700)
            order = [ORDER.index((k, i)) for k in builder.KEYS for i in range(2)]
            compiler = Delivery([specs[j] for j in order], [jobs[j] for j in order])
            target, attr = (
                (attention.joint, "inspect_binary") if builder is attention
                else (triangle, "_inspect")
            )
            scanner = timed_check(getattr(target, attr), start, checks)
            with (
                patch.object(builder, "subprocess", compiler),
                patch.object(target, attr, scanner),
            ):
                receipts[builder] = builder.build(folder=folder, expected=pins)
            require(not compiler.todo and len(checks) == len(receipts) * 4)
            files = json.loads((folder / "build.json").read_bytes())["binary_sha256"]
            require(files == {
                k: jobs[ORDER.index((k, 0))].result()["sha256"] for k in pins
            })
        clocks = [job.result() for job in jobs]
    wave = max(clock["end_s"] for clock in clocks)
    cpu_s = cpu() - before
"""


def control():
    path = budget.clocks.clock.ROOT / "tpf-parallel-cores.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == CONTROL)
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(obj["job_id"] == 10009 and obj["manifest_sha256"] == PRIOR)
    return obj


def stage(root):
    control()
    folder = prior.stage(root)
    require(prior.manifest(folder) == PRIOR)
    for name in ("hopper_probe.sh", "hopper.sbatch"):
        path = folder / name
        replace(path, rerun.sha(path), [(prior.NAME, NAME, 1)])
    reader = folder / "hopper_checks.py"
    replace(
        reader,
        rerun.sha(reader),
        [(prior.NAME, NAME, 2), ("int(job) > 10008", "int(job) > 10009", 1)],
    )
    payload = folder / PROBE
    text = payload.read_text()
    loop = text[
        text.index("    with ThreadPoolExecutor(") : text.index(
            "    published = perf_counter()"
        )
    ]
    helpers = inspect.getsource(timed_check) + "\n" + inspect.getsource(timeline)
    replace(
        payload,
        SOURCE,
        [
            (
                "Only nvcc runs concurrently.",
                "The serial verifier waits for each compiler independently.",
                1,
            ),
            ("spec, clock = self.todo[0]", "spec, future = self.todo[0]", 1),
            (
                '        require(SR.digest(spec.binary) == clock["sha256"])',
                "        clock = future.result()\n"
                '        require(SR.digest(spec.binary) == clock["sha256"])',
                1,
            ),
            ("def validate(row):", helpers + "\ndef validate(row):", 1),
            ('"cpu_s"', '"children_cpu_s"', 2),
            ('            "commands",', '            "commands", "inspections",', 1),
            ('("version", 3)', '("version", 4)', 1),
            ("    return row\n", "    timeline(row)\n    return row\n", 1),
            (loop, PIPELINE, 1),
            ("version=3,", "version=4,", 1),
            ("wave_s=end - start,", "wave_s=wave,", 1),
            ("publish_s=published - end,", "publish_s=published - start - wave,", 1),
            ("cpu_s=cpu_s,", "children_cpu_s=cpu_s, inspections=checks,", 1),
            ("attention=receipts[0]", "attention=receipts[attention]", 1),
            ("multiplication=receipts[1]", "multiplication=receipts[triangle]", 1),
        ],
    )
    return folder


_runner = prior.prior.base.stack.build.joint._private_runner()
_dry, _validate = _runner.manifest, _runner.validate


def staged(folder):
    guards = (*prior.prior.base.stack.graph.GUARDS, PROBE)
    require(all((folder / n).resolve(strict=True) == folder / n for n in guards))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in guards)
    return hashlib.sha256(index.encode()).hexdigest()


def manifest(folder, worker="worker-5"):
    require(worker == "worker-5" and staged(folder) == STAGED)
    require(_dry(folder, worker) == SNAPSHOT)
    return SNAPSHOT


def validate(folder, data, job):
    require(type(job) is int and job > 10009)
    return _validate(folder, data, job)


_runner.NAME, _runner.stage, _runner.__doc__ = NAME, stage, __doc__
_runner.manifest, _runner.validate = manifest, validate
emit, run, main = _runner.emit, _runner.run, _runner.main


def report(folder, data, job):
    validate(folder, data, job)
    base = control()
    duration, covered = timeline(data)
    calls = data["commands"]
    overlap = min(c["end_s"] for c in calls) - max(c["start_s"] for c in calls)
    lines = [
        "# Checking the Hopper extensions as compilation finishes",
        "",
        f"[Job {job}](tpf-parallel-pipeline.json) and [10009](tpf-parallel-cores.md) "
        "ran on the same worker with one H100 and 16 allocated CPU threads. "
        f"The new probe saw {data['available_cores']} physical cores and bound the "
        "eight compilers to distinct cores. Each frozen builder checked both "
        "replicas against the instruction hashes from [9556](tpf-joint-build-768.json) "
        "and [9711](tpf-tri-build-768.json). A clean process checked all four imports. "
        "Neither probe trained a model or retained any libraries.",
        "",
        f"| Measured seconds | 10009 | {job} | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("ready_s", "Torch import, device setup, sources and commands"),
        ("wave_s", "Compiler wave"),
        ("publish_s", "Checks and publication after the wave"),
        ("load_s", "Fresh interpreter and imports"),
        ("elapsed_s", "Total"),
    ):
        lines.append(
            f"| {label} | {base[key]:.3f} | {data[key]:.3f} | "
            f"{data[key] - base[key]:+.3f} |"
        )
    lines.extend(
        [
            "",
            "The new wave ends at the last observed compiler exit. Job 10009 "
            "included final hashing and pool shutdown in the wave. Those costs "
            "now fall into the remaining time if they extend past the last exit. "
            "Both totals exclude shell staging, Slurm step launch and builder "
            "interpreter startup. Each row compares single trials.",
            "",
            f"The eight compiler processes overlapped for {overlap:.2f} s. "
            f"Child processes used {data['children_cpu_s']:.2f} CPU seconds, including "
            "compilers and inspection tools before the fresh import.",
            "",
            "## Time inside the eight binary inspections",
            "",
            f"Of {duration:.3f} s inside the original inspection functions, "
            f"{covered:.3f} s ran before the last compiler finished and "
            f"{duration - covered:.3f} s after. These intervals are already included "
            "in the total. Overlap alone cannot establish the wall time saved. "
            "Times below start at compiler pool entry.",
            "",
            "| Extension | Copy | Compiler finish s | Check start s | Check end s |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for j, check in zip((2, 6, 3, 7, 0, 4, 1, 5), data["inspections"], strict=True):
        c = calls[j]
        lines.append(
            f"| {c['role']} | {c['copy'] + 1} | {c['end_s']:.3f} | "
            f"{check['start_s']:.3f} | {check['end_s']:.3f} |"
        )
    projections = budget.report(budget.clocks.clock.ROOT, data["elapsed_s"])
    lines.extend(
        [
            "",
            projections.replace(
                "## Budget for a 200-update allocation",
                "## Projected cold training cost with and without setup overlap",
                1,
            ).rstrip(),
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "checkout"), data, int(sys.argv[2])))
    else:
        main()
