"""Prepare the 8181 bias-norm screen in a disposable one-GPU checkout.

Run as a module with worker-N for a local dry run. Only --submit contacts
the cluster. Use --emit to export the stdlib reader, then --validate JOB on
its JSON output to check the local snapshot and recompute the decision.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import bias_norm_probe as probe
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.tpf_replay_share import CHECKS, JOB, LAUNCH

NAME = "bias-norm"
MANIFEST = "88d425f3a363e077ac694b294448feab8958c77cd00704a82cfcc7457ab45547"
UNPACK = "962253d41bdba3174b19aacee5c39ee0f28c4f03b9dcf07ecc211fae7ccd20fc"
SOURCES = (
    "check_pair_norm.py bias_norm_probe.py pair_norm.py "
    "pair_norm_bf16.py pair_norm_grad.py"
)
READER = """    if exp == "bias-norm":
        from scripts.openbind.profiling import bias_norm_probe as probe

        require(target == "8181" and len(rows) == 1 and float(info[0][1]) == 700)
        require(re.fullmatch("worker-([0-9]|10)", worker))
        for name in ("check.log", "input.sha256"):
            require((folder / name).is_file() and not (folder / name).is_symlink())
        digest = (folder / "input.sha256").read_text().strip()
        require(digest == NORM_CAPTURES[8181][2])
        probe.validate(rows[0])
        return dict(**result, capture_job=8181, input_sha256=digest, crop=768,
                    records=rows)
"""


def stage(root):
    folder = tpf_slot60.checkout(Path(root))
    shell = rerun.HERE / "hopper_probe.sh"
    require(rerun.sha(shell) == LAUNCH)
    readers = shell.read_text().split("readers=(", 1)[1].split(")", 1)[0].split()
    for name in (
        *readers,
        "check_pair_norm.py",
        "bias_norm_probe.py",
        "hopper.sbatch",
        shell.name,
    ):
        src = rerun.HERE / name
        require(src.resolve(strict=True) == src and not (folder / name).exists())
        shutil.copy(src, folder / name)
    require(
        rerun.sha(folder / "check_pair_norm.py") == UNPACK
        and rerun.sha(folder / "pair_norm.py") == rerun.NORM_SHA256
        and rerun.sha(folder / "pair_norm_bf16.py") == rerun.DIRECT_SHA256
        and rerun.sha(folder / "pair_norm_grad.py") == rerun.GRAD_SHA256
    )
    replace(
        folder / shell.name,
        LAUNCH,
        [
            ("pair-grad", NAME, 3),
            (
                "    bias-norm)\n        [[ $target =~ ^(8180|8181|8192)$ ]]\n"
                "        files+=(check_pair_norm.py check_pair_grad.py pair_norm.py "
                "pair_norm_bf16.py pair_norm_grad.py)",
                "    bias-norm)\n        [[ $target == 8181 ]]\n"
                f'        files+=({SOURCES} "${{readers[@]}}")',
                1,
            ),
            (
                "dest=$(mktemp -d",
                'pending=$(squeue -a -h -t PENDING -w "$4" -o %i)\n'
                "[[ -z $pending ]]\ndest=$(mktemp -d",
                1,
            ),
        ],
    )
    replace(
        folder / "hopper.sbatch",
        JOB,
        [
            ("#SBATCH --time=00:30:00", "#SBATCH --time=00:10:00", 1),
            ("pair-grad", NAME, 2),
            (
                "            python -m scripts.openbind.profiling.check_pair_grad",
                '            [[ $(cat "$case_dir/id") == 8181 ]]\n'
                "            python -m scripts.openbind.profiling.bias_norm_probe",
                1,
            ),
        ],
    )
    marker = '    if exp in ("pair-norm", "pair-bf16", "pair-grad"):'
    replace(
        folder / "hopper_checks.py",
        CHECKS,
        [
            (
                "SOURCES = {",
                f'SOURCES = {{\n    "{NAME}": "{SOURCES} hopper_checks.py",',
                1,
            ),
            (marker, READER + marker, 1),
        ],
    )
    return folder


def validate(data, job):
    require(type(job) is int and job > 9675)
    probe.checks.expect(
        data,
        dict(
            experiment=NAME,
            job_id=job,
            capture_job=probe.CAPTURE,
            input_sha256=probe.DIGEST,
            crop=768,
            manifest_sha256=MANIFEST,
            records=[lambda value: bool(probe.validate(value))],
        ),
    )
    return data


def run(folder, worker, action):
    require(re.fullmatch(r"worker-([0-9]|10)", worker) and action in ("dry", "submit"))
    cmd = [
        "bash",
        str(folder / "hopper_probe.sh"),
        "dry",
        NAME,
        str(probe.CAPTURE),
        worker,
    ]
    root = folder.parents[2]
    result = subprocess.check_output(cmd, cwd=root, text=True)
    require(
        result.splitlines()
        == [f"{MANIFEST}  hopper.sha256", f"dry {NAME} 8181 {worker}"]
    )
    print(result, end="", flush=True)
    if action == "submit":
        cmd[2] = action
        subprocess.run(cmd, cwd=root, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--submit", action="store_true")
    group.add_argument("--emit", action="store_true")
    group.add_argument("--validate", type=int)
    args = cli.parse_args()
    if args.emit or args.validate is not None:
        if args.worker:
            cli.error("No worker required")
    elif not args.worker:
        cli.error("Pass one worker for dry run or submission")
    if args.validate is not None:
        data = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(data, allow_nan=False, indent=2))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            staged = stage(Path(tmp) / "snapshot")
            if args.emit:
                print((staged / "hopper_checks.py").read_text())
            else:
                run(staged, args.worker, "submit" if args.submit else "dry")
