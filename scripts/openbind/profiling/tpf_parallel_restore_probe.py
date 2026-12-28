"""Measure a fresh-process restart on eight H100s using one private build.

Rehearse locally with worker-N and use --submit worker-N only on an idle node.
The single 20-minute job discards its scratch directory and loads no training
data. Pipe --emit to PYTHONPATH=. python3 -BS - results-JOB at the campaign.
Pipe its single anonymous export into --validate JOB on the original checkout.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_build_restore_probe as single
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-parallel-restore"
PROBE = "tpf_parallel_restore.py"
PRIOR = "80df8f04631b160559f51d80b232a57f85b6e922d7ff2bae4d6523f4896700bc"
SHELL = "f40da01bcc1b6d38841b9561f3354e03365b9c09beea3437d202ec468aa53bab"
BATCH = "c9e9657b75e635588e85a2db4bed7248ff322ba76e8baa7201d2622804979948"
READER = "b95399e627a9db902d1d49b94a5277b81012648286248d9f1351a7d7ee059305"


def stage(root):
    """Extend only the pinned 9713 build and its disposable Slurm script."""
    folder = single.stage(Path(root))
    require(single.manifest(folder) == PRIOR)
    src, dst = rerun.HERE / PROBE, folder / PROBE
    require(
        src.resolve(strict=True) == src
        and src.is_file()
        and not dst.exists()
        and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    files = (single.PROBE, f"{single.PROBE} {PROBE}", 1)
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            (single.NAME, NAME, 1),
            files,
        ],
    )
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [
            (single.NAME, NAME, 1),
            (
                "--gres=gpu:nvidia_h100_80gb_hbm3:1",
                "--gres=gpu:nvidia_h100_80gb_hbm3:8",
                1,
            ),
            ("--mem=64G", "--mem=256G", 1),
            ("--cpus-per-task=8", "--cpus-per-task=64", 1),
            (
                "scratch=$(mktemp",
                """[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 ]]
[[ $SLURM_CPUS_PER_TASK == 64 && $SLURM_GPUS_ON_NODE == 8 ]]
scratch=$(mktemp""",
                1,
            ),
            ("profiling.tpf_build_restore |", "profiling.tpf_parallel_restore |", 1),
        ],
    )
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (single.NAME, NAME, 2),
            files,
            (
                "len(info) == 1 and info[0][0] == GPU and positive(float(info[0][1]))",
                "len(info) == 8 and all(name == GPU and float(w) == 700 "
                "for name, w in info)",
                1,
            ),
            ("            and float(info[0][1]) == 700\n", "", 1),
            ("import tpf_build_restore\n", "import tpf_parallel_restore\n", 1),
            (
                "tpf_build_restore.validate(row)",
                "tpf_parallel_restore.validate(row)",
                1,
            ),
        ],
    )
    return folder


_runner = joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate
main = _runner.main


def costs(data):
    """Charge the same staging and slowest-rank costs in both startup probes."""
    stage_s = data["stage_s"]
    walls, charges, rows = [], [], []
    for trial in data["trials"]:
        basic, full = trial["init"]["wall_s"], trial["load"]["wall_s"]
        ranks = trial["load"]["workers"]
        verify = max(rank["verify_s"] for rank in ranks)
        load = max(rank["load_s"] for rank in ranks)
        # Keep negative wall differences in the report. Allow no credit for
        # noisy speedups when screening the extra cost of a fresh process.
        walls.append(stage_s + full - basic)
        charge = stage_s + max(full - basic, verify + load)
        charges.append(charge)
        rows.append(
            f"| {trial['trial']} | {trial['order'][0]} | {basic:.3f} | {full:.3f} "
            f"| {verify:.4f} | {load:.4f} | {walls[-1]:+.3f} | {charge:.3f} |"
        )
    return walls, charges, rows


def report(folder, data, job):
    from scripts.openbind.profiling import stack_build_clock as clock

    validate(folder, data, job)
    path = clock.ROOT / "stack-build-clock.json"
    first, last = clock.validate(
        json.loads(path.read_bytes(), object_pairs_hook=unique)
    )[-2:]
    budget = (first["allocation_s"] - first["before_step_s"]) - (
        last["allocation_s"] - last["before_step_s"]
    )
    require(budget > 0)
    other = json.loads(
        (clock.ROOT / "tpf-build-restore.json").read_bytes(), object_pairs_hook=unique
    )
    with tempfile.TemporaryDirectory() as tmp:
        single.validate(single.stage(Path(tmp) / "prior"), other, 9713)
    require(other["text_sha256"] == data["text_sha256"])
    same = sum(
        other["file_sha256"][k] == data["file_sha256"][k]
        for k in ("forward", "backward")
    )
    stage_s = data["stage_s"]
    walls, charges, rows = costs(data)
    return "\n".join(
        [
            "# Concurrent attention library startup on eight H100s",
            "",
            f"[Job {job}](tpf-parallel-restore.json) created one private build "
            f"({data['cold_build_s']:.2f} s), verified its outputs "
            f"({data['cold_verify_s']:.3f} s) and staged a shared local copy "
            f"({stage_s:.3f} s). All three pairs used that copy within one job.",
            "",
            "Each arm launches eight fresh processes, one per GPU. Both initialize "
            "Torch and CUDA. Only the load arm verifies and imports the extensions. "
            "The eight import intervals must overlap. All times are in seconds.",
            "",
            "| Pair | First | Init wall | Load wall | Slowest check | Slowest import "
            "| Stage + wall Δ | Screen cost |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"Median staging plus wall difference was {median(walls):+.3f} s. "
            "For the screening estimate, add the staging cost to the larger of "
            "the wall difference and the sum of both slowest component times. "
            f"{sum(c < budget for c in charges)}/3 fit the estimated "
            f"[{budget:g} s budget](stack-build-clock.md) for 200 updates.",
            "",
            "Both recorded GPU instruction digests matched the independent "
            f"[one-GPU build](tpf-build-restore.json). {same}/2 complete library "
            "files matched across jobs. Any future reuse needs to verify the "
            "exact files approved for that build, including the host code.",
            "",
            "The original training pair already included verified imports in both "
            "arms. These measurements test local contention and process startup. "
            "They exclude cross-job storage, build provenance checks across jobs "
            "and training. All temporary libraries were discarded.",
        ]
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            raw = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "trial"), raw, int(sys.argv[2])))
    else:
        main()
