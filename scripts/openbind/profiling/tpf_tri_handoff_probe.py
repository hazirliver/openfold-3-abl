"""Rehearse a disposable eight-GPU transfer and execution check with worker-N.

Use --submit worker-N for one idle host and one 20-minute synthetic job.
Pipe --emit to PYTHONPATH=. python3 -BS - results-JOB in the campaign.
Check the aggregate with --validate JOB locally. Use --report JOB to read it.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import tpf_tri_handoff as adapter
from scripts.openbind.profiling import tpf_tri_restore_probe as prior
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-tri-handoff"
PRIOR = "d5ea35d5424210b01211a9d4047a09a989170753e5c589d4a15f710872d92c67"
RESULT = "8872266e06f1527f09bac79e42e5ebeec0afaca2bc190436384719e924b25258"
SHELL = "e0654f18bd7165a251ea174deaaca4ab6105c4a3ccd246adf77e5ecbbcb4a834"
BATCH = "1a6f1c3af5e3466459f6e9a2de58aed2a725224d85209027bed7b176c8e0774f"
READER = "1dc355de0b629bc56a72b0003c75bbafbd113d99176a810ad622005d29b26c69"


def stage(root):
    folder = prior.stage(Path(root))
    require(prior.manifest(folder) == PRIOR)
    adapter.adapt(folder)
    for name, pin, count in (
        ("hopper_probe.sh", SHELL, 1),
        ("hopper.sbatch", BATCH, 1),
        ("hopper_checks.py", READER, 2),
    ):
        replace(folder / name, pin, [(prior.NAME, NAME, count)])
    return folder


_runner = prior.parallel.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate


def estimates(margins, charge):
    """Replay the previous allocation model with a per-launch delivery cost."""
    clock = prior.clock
    root = clock.clock.ROOT
    history = clock.clock.validate(
        json.loads(
            (root / "stack-build-clock.json").read_bytes(), object_pairs_hook=unique
        )
    )
    offset = median(x["before_step_s"] for x in history if not x["prebuild"])
    for seed, stem, margin in zip(
        (42, 43), (clock.STEM, clock.STEM43), margins, strict=True
    ):
        path = root / f"{stem}-clock.json"
        require(path.resolve(strict=True) == path)
        a, b = clock.validate(
            json.loads(path.read_bytes(), object_pairs_hook=unique), seed43=seed == 43
        )
        control = a["allocation_s"] - a["before_step_s"] + offset
        build = b["before_step_s"] - offset
        trial = b["allocation_s"] - build
        require(control - trial == margin and build > 0)
        saved = margin - charge
        launches = 1 + int(build / saved) if saved > 0 else "never"
        gain = control / (trial + charge) - 1
        yield (
            f"| {seed} | {control:g} | {trial + charge:.2f} | {gain:+.2%} "
            f"| {build:g} | {launches} |"
        )


def report(folder, data, job):
    validate(folder, data, job)
    reference = prior.clock.clock.ROOT / "tpf-tri-restore.json"
    require(reference.resolve(strict=True) == reference)
    raw = reference.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RESULT)
    previous = json.loads(raw, object_pairs_hook=unique)
    require(
        previous["job_id"] == 9769
        and previous["manifest_sha256"] == PRIOR
        and previous["text_sha256"] == data["text_sha256"]
    )
    exact = sum(
        data["file_sha256"][k] == previous["file_sha256"][k]
        for k in ("input", "output")
    )
    margins = prior.budgets()
    walls, charges, rows = [], [], []
    moves = data["transfers"]
    for trial, move in zip(data["trials"], moves, strict=True):
        (wall,), (charge,), (row,) = prior.parallel.costs(
            dict(stage_s=move["read_s"], trials=[trial])
        )
        walls.append(wall)
        charges.append(charge)
        rows.append(row + f" {move['write_s']:.3f} | {move['read_s']:.3f} |")
    both = max(c + m["write_s"] for c, m in zip(charges, moves, strict=True))
    checks = data["checks"]
    totals = {k: sum(check[k] for check in checks) for k in checks[0]}
    return "\n".join(
        [
            "# Multiplication startup and execution after transfer",
            "",
            f"[Job {job}](tpf-tri-handoff.json) built two private libraries in "
            f"{data['cold_build_s']:.2f} s and verified them in "
            f"{data['cold_verify_s']:.3f} s. "
            f"Each load arm wrote and synced {moves[0]['bytes']:,} bytes to a new "
            "unnamed file on the results filesystem. Read time includes staging "
            "a fresh local copy and checking the bytes and CUDA instructions.",
            "",
            "Each pair compares eight fresh processes starting Torch and CUDA "
            "with and without verified imports. All eight imports must overlap. "
            "Times are seconds.",
            "",
            "| Pair | First | Init wall | Load wall | Slowest check | Slowest import "
            "| Read + wall Δ | Screen cost | Write | Read |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"Median read plus wall difference was {median(walls):+.3f} s. "
            "The screen charges readback and local staging plus the larger of the "
            "wall difference and the sum of the slowest check and slowest import. "
            f"{sum(c < min(margins) for c in charges)}/4 fit the estimated 200-update "
            f"margins of [{margins[0]:g} s]({prior.clock.STEM}-clock.md) and "
            f"[{margins[1]:g} s]({prior.clock.STEM43}-clock.md). "
            f"Including each write, the largest charge was {both:.3f} s. "
            f"Remaining time under the smaller margin is {min(margins) - both:+.3f} s.",
            "",
            f"A separate wave executed both projections on each of {len(checks)} H100s "
            "using synthetic inputs in both orientations. Against the installed wheel, "
            f"{totals['output_tensors']} outputs, "
            f"{totals['saved_tensors']} saved-state slots "
            "(including empty placeholders) and "
            f"{totals['gradients']} gradients matched "
            "bitwise. Each rank also checked inputs and both random "
            "number generator states. "
            "The backward kernels came from the installed wheel.",
            "",
            "Both CUDA instruction hashes matched the independent "
            f"[9769 build](tpf-tri-restore.json). {exact}/2 full library hashes "
            "matched across builds. Reuse would require a trusted source for the "
            "exact files, including host code.",
            "",
            "## Estimated return on a reusable build",
            "",
            "Remove the estimated prebuild from both historical allocations "
            "and charge the trial the largest write-inclusive cost each time. "
            "The final column counts identical 200-update launches needed to "
            "repay one historical trial build and finish ahead. Warmup and "
            "teardown stay fixed. All durations are in seconds.",
            "",
            "| Seed | Control | Warm trial | Throughput | Build | Launches |",
            "|---:|---:|---:|---:|---:|---:|",
            *estimates(margins, both),
            "",
            "This extends the [local import "
            "test](tpf-tri-restore.md). All pairs used "
            "one build. Same-job readback may hit the page cache. The projections "
            "exclude the separate execution wave and cross-job verification. "
            "The job ran no training and retained no libraries.",
        ]
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "trial"), data, int(sys.argv[2])))
    else:
        _runner.main()
