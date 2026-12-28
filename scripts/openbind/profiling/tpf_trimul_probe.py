"""Stage one synthetic 768-token TPF output projection test in a private copy.

worker-N rehearses locally and --submit worker-N runs the same snapshot. Pipe
--emit to PYTHONPATH=. python3 -BS - results-JOB inside the private campaign,
then pipe that JSON into --validate JOB locally. Both readers check the digest
of the current dry run and run the staged standard-library payload validator.
"""

import argparse
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.tpf_replay_share import CHECKS, JOB, LAUNCH

NAME = "tpf-trimul"
# The existing compile helper has a lazy import of hopper_attention.tensors.
# Keep that module in the import check. The synthetic test reads no captures.
FILES = "tpf_trimul.py tpf_trimul_variant.py tpf_tune_sr.py hopper_attention.py"
BUILDER = "2098f873e1070a2fca65f82b22efefe5ec61212c417b1c680b27b72ccd9dc839"
PLACEMENT = """available() {
    local pending
    pending=$(squeue -a -h -t PENDING -w "$1" -o %i)
    [[ -z $pending ]]
    sinfo -p main -N -h -t idle -o '%N %G' |
        awk -v w="$1" '$1==w && /h100.*:8/ {found=1} END{exit !found}'
}
available "$4"
"""
BATCH = """[[ $1 == tpf-trimul && $2 == 768 && $RUNTIME == 8399 ]]
scratch=$(mktemp -d "$base/trimul.XXXXXXXX")
python -B -m scripts.openbind.profiling.tpf_trimul "$scratch" | tee check.log
"""
READ = """    log = folder / "check.log"
    require(exp == "tpf-trimul" and target == "768" and len(rows) == 1
            and re.fullmatch("worker-([0-9]|10)", worker)
            and float(info[0][1]) == 700
            and all(p.is_file() and not p.is_symlink() for p in
                    (log, root/"selection", root/"id",
                     root/"job.log", root/"hopper.sha256"))
            and not (folder / "input.sha256").exists())
    return dict(**result, **payload(rows[0]))


def payload(row):
    from scripts.openbind.profiling import tpf_trimul
    require(type(row) is dict and type(row.get("crop")) is int and row["crop"] == 768
            and not {"experiment", "job_id", "manifest_sha256", "capture_job",
                     "input_sha256"}.intersection(row))
    require(tpf_trimul.validate(row) is not False)
    return row


"""


def _span(text, start, end):
    return text[text.index(start) : text.index(end, text.index(start) + 1)]


def stage(root):
    folder = tpf_slot60.checkout(Path(root))
    shell, batch, reader = (
        folder / n for n in ("hopper_probe.sh", "hopper.sbatch", "hopper_checks.py")
    )
    for path in (shell, batch, reader, *(folder / n for n in FILES.split())):
        src = rerun.HERE / path.name
        require(src.resolve(strict=True) == src and not path.exists())
        shutil.copyfile(src, path)
    require(rerun.sha(folder / "tpf_tune_sr.py") == BUILDER)
    text = shell.read_text()
    replace(
        shell,
        LAUNCH,
        [
            (
                _span(text, "files=(hopper.sbatch)", "tmp=$(mktemp -d)"),
                f"[[ $experiment == {NAME} && $target == 768 ]]\n"
                f"files=(hopper.sbatch hopper_checks.py {FILES})\n",
                1,
            ),
            (_span(text, "if [[ $experiment == bias-softmax", "bash -n "), "", 1),
            (
                "if [[ $action == dry ]]; then exit 0; fi",
                "if [[ $action == dry ]]; then exit 0; fi\n"
                "printf '%s  hopper.sha256\\n' \"${5:?}\" | sha256sum --quiet -c -",
                1,
            ),
            (
                "source ./pilot.env",
                "# shellcheck source=/dev/null\nsource ./pilot.env",
                1,
            ),
            (_span(text, "sinfo -p main", "dest=$(mktemp -d"), PLACEMENT, 1),
            (
                _span(text, "limits=()", '-w "$4" -J'),
                'available "$4"\nfor v in "${!SBATCH_@}"; do unset "$v"; done\n'
                "sbatch --parsable --time=00:20:00 ",
                1,
            ),
            ('hopper.sbatch "$2" "$target"', 'hopper.sbatch "$2" "$3"', 1),
        ],
    )
    text = batch.read_text()
    replace(
        batch,
        JOB,
        [
            ("#SBATCH --time=00:30:00", "#SBATCH --time=00:20:00", 1),
            (text[text.index('case "$1" in') :], BATCH + "touch verified\n", 1),
        ],
    )
    # Keep the shared manifest, job, GPU and log checks. Omit unrelated lazy
    # imports so the synthetic snapshot has no dependency on capture readers.
    text = reader.read_text()
    small = (
        f'SOURCES = {{"{NAME}": "{FILES} hopper_checks.py"}}\n\n'
        + "\n".join(
            inspect.getsource(f) for f in (require, checks.finite, checks.positive)
        )
        + "\n"
    )
    replace(
        reader,
        CHECKS,
        [
            (_span(text, "REPLAY = ", "def manifest("), small, 1),
            (
                _span(
                    text,
                    '    if exp in ("pair-norm", "pair-bf16", "pair-grad"):',
                    'if __name__ == "__main__":',
                ),
                READ,
                1,
            ),
        ],
    )
    return folder


def _cmd(folder, worker, mode):
    require(
        type(worker) is str
        and re.fullmatch("worker-([0-9]|10)", worker)
        and mode in ("dry", "submit")
    )
    return ["bash", str(folder / "hopper_probe.sh"), mode, NAME, "768", worker]


def manifest(folder, worker="worker-0"):
    dry = subprocess.check_output(
        _cmd(folder, worker, "dry"), cwd=folder.parents[2], text=True
    )
    pin, line = dry.splitlines()
    require(
        re.fullmatch("[a-f0-9]{64}  hopper.sha256", pin)
        and line == f"dry {NAME} 768 {worker}"
    )
    return pin[:64]


def run(folder, worker, mode):
    command = _cmd(folder, worker, mode)
    pin = manifest(folder, worker)
    if mode == "dry":
        print(f"{pin}  hopper.sha256\ndry {NAME} 768 {worker}")
    else:
        subprocess.run([*command, pin], cwd=folder.parents[2], check=True)


def emit(folder):
    # Check the locally reproduced digest before importing the staged payload.
    text = (folder / "hopper_checks.py").read_text()
    marker = "    rows = ["
    require(text.count(marker) == 1)
    return text.replace(
        marker,
        f'    require(result["manifest_sha256"] == "{manifest(folder)}")\n' + marker,
    )


CHECK = """import json, sys
from scripts.openbind.profiling import hopper_checks as checks
data = json.load(sys.stdin, object_pairs_hook=checks.unique)
checks.payload(data)
"""


def validate(folder, data, job):
    require(type(job) is int and job > 0 and type(data) is dict)
    payload = data.copy()
    for k, v in dict(
        job_id=job, experiment=NAME, manifest_sha256=manifest(folder)
    ).items():
        require(type(payload.get(k)) is type(v) and payload.pop(k) == v)
    result = subprocess.run(
        [sys.executable, "-BS", "-c", CHECK],
        cwd=folder.parents[2],
        input=json.dumps(payload, allow_nan=False),
        text=True,
        capture_output=True,
    )
    require(result.returncode == 0)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--validate", type=int)
    args = cli.parse_args()
    if bool(args.worker) == (args.emit or args.validate is not None):
        cli.error("Pass one worker for rehearsal or submission, none for reading")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "checkout")
        if args.emit:
            print(emit(folder))
        elif args.validate is not None:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(
                json.dumps(
                    validate(folder, data, args.validate), allow_nan=False, indent=2
                )
            )
        else:
            run(folder, args.worker, "submit" if args.submit else "dry")


if __name__ == "__main__":
    main()
