"""Compare stock and batched indexing at 768 tokens or with --crop 384.

worker-N rehearses locally. --check worker-N only checks runtime and placement.
--submit worker-N requests one H100 for up to 15 minutes. In the campaign,
pipe --emit to python3 -BS - results-JOB, then send its anonymous JSON to
--validate JOB in the original checkout.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling import tpf_trimul_probe as original
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "group-index"
SCRIPT = "check_group_index.py"
READER = "hopper_checks.py"
PATCH = "group-index.patch"
NEW = "group-index-batch.patch"
CHECK = "155de8b824d8bf58cef209ff0dc5db13d53c4e2657be920824aced6f20d49bbf"
BATCH = "64f73b221a1c4622b9f97410c9d3029194b9303fa147692a4cc9f4d0ab336beb"
OLD = "806ec054e622b49d73ed751c18c61f24a598ce9b379a9903204ff020e4e8a738"
MANIFEST = "f09dfd25e315691b50f4dcdb8678ad34bfb20550c7f90a563ebedc8b23dab4ee"
# These two private files stay outside the uploaded archive.
LAUNCH = "9c2a698ce4465d205a927c230aee20fca8cee84461b455e4d5a993038c71be29"
CHECKS = "27a78cf1905e4db00ae9289fd3af727b9274df6c18608d5bf0f2235f1b6c11dd"
MANIFEST_384 = "a5d248e80ece6a9b2d036f0815e6048be5ba67ba0c5491bd0d253c203289332d"
LAUNCH_384 = "d8afb1f614c9880f26dfb8337d44fdcf3ee13fbc465ba071cfe2763ecbe66f20"


def _pins(crop):
    require(type(crop) is int and crop in (384, 768))
    if crop == 384:
        return MANIFEST_384, LAUNCH_384, original.CHECKS
    return MANIFEST, LAUNCH, CHECKS


def stage(root, *, crop=768):
    """Keep the stock tree pristine. Only candidate() applies the private diff."""
    _pins(crop)
    folder = original.stage(Path(root))
    require(original.manifest(folder) == joint.MANIFEST_9707)
    require(
        rerun.sha(folder / PATCH) == rerun.INDEX_PATCH
        and rerun.sha(folder / NEW) == BATCH != rerun.INDEX_PATCH
        and rerun.sha(folder / READER) == joint.READER
        and not (folder / SCRIPT).exists()
    )
    shutil.copyfile(folder / NEW, folder / PATCH)
    for name in (SCRIPT, READER):
        src = rerun.HERE / name
        require(src.resolve(strict=True) == src)
        shutil.copyfile(src, folder / name)
    require(rerun.sha(folder / SCRIPT) == CHECK)
    reader = folder / READER
    require(rerun.sha(reader) == original.CHECKS)
    if crop == 768:
        replace(folder / SCRIPT, CHECK, [("384", "768", 3)])
        old = original._span(reader.read_text(), "def group_index(", "def pair_swiglu(")
        scaled = old.replace("384", "768").replace("rows=4416", "rows=8832")
        scaled = scaled.replace("multiple_choices=96", "multiple_choices=192")
        replace(reader, original.CHECKS, [(old, scaled, 1)])

    # The original group-index archive includes just the two comparison files
    # and the job script. The stdlib reader is sent separately on stdin.
    shell = folder / "hopper_probe.sh"
    submit = shell.read_text().splitlines()[-1]
    transport = submit.split(" | ", 1)[1]
    label = (original.NAME, NAME, 1)
    limit = ("--time=00:20:00", "--time=00:15:00", 1)
    replace(
        shell,
        joint.SHELL,
        [
            label,
            limit,
            ("$target == 768", f"$target == {crop}", 1),
            ("hopper_checks.py " + original.FILES, f"{SCRIPT} {PATCH}", 1),
            ("^worker-[0-9]+$", "^worker-([0-9]|10)$", 1),
            ("dry|submit)", "dry|check|submit)", 1),
            (
                'available "$4"\ndest=',
                f"""available "$4"
if [[ $5 == check ]]; then
    echo "Runtime and placement verified"
    exit 0
fi
[[ $5 == submit && $2 == group-index && $3 == {crop} ]]
dest=""",
                1,
            ),
            (
                "tar xzf -\n",
                "tar xzf -\n"
                "printf '%s  hopper.sha256\\n' \"$6\" | sha256sum --quiet -c -\n",
                1,
            ),
            ('"$target" "$worker")', '"$target" "$worker" "$action" "$5")', 1),
            (
                submit,
                f"if [[ $action == check ]]; then\n    {transport} </dev/null\n"
                f"else\n    {submit}\nfi",
                1,
            ),
        ],
    )
    replace(
        folder / "hopper.sbatch",
        joint.BATCH,
        [
            label,
            limit,
            ("$2 == 768", f"$2 == {crop}", 1),
            ('scratch=$(mktemp -d "$base/trimul.XXXXXXXX")\n', "", 1),
            (
                'profiling.tpf_trimul "$scratch"',
                'profiling.check_group_index --hopper --tokens "$2"',
                1,
            ),
        ],
    )
    return folder


def _cmd(folder, worker, action, *, crop=768):
    _pins(crop)
    require(
        type(worker) is str
        and re.fullmatch("worker-([0-9]|10)", worker)
        and action in ("dry", "check", "submit")
    )
    return ["bash", str(folder / "hopper_probe.sh"), action, NAME, str(crop), worker]


def manifest(folder, worker="worker-0", *, crop=768):
    expected, launch, checks = _pins(crop)
    for name, pin in (("hopper_probe.sh", launch), (READER, checks), (PATCH, BATCH)):
        path = folder / name
        require(path.is_file() and path.resolve() == path and rerun.sha(path) == pin)
    dry = subprocess.check_output(
        _cmd(folder, worker, "dry", crop=crop), cwd=folder.parents[2], text=True
    )
    pin, line = dry.splitlines()
    require(
        re.fullmatch("[a-f0-9]{64}  hopper.sha256", pin)
        and pin[:64] == expected != OLD
        and line == f"dry {NAME} {crop} {worker}"
    )
    return pin[:64]


def run(folder, worker, action, *, crop=768):
    cmd = _cmd(folder, worker, action, crop=crop)
    pin = manifest(folder, worker, crop=crop)
    if action == "dry":
        print(f"{pin}  hopper.sha256\ndry {NAME} {crop} {worker}")
    else:
        subprocess.run([*cmd, pin], check=True, cwd=folder.parents[2])


def emit(folder, *, crop=768):
    # Pin the selection before extract can dispatch any other lazy reader.
    pin = manifest(folder, crop=crop)
    source = (folder / READER).read_text().split('if __name__ == "__main__":')[0]
    source += f"""
try:
    require(len(sys.argv) == 2 and re.fullmatch("results-[1-9][0-9]*", sys.argv[1]))
    root, folder = Path.cwd(), Path.cwd() / sys.argv[1]
    for path in (root / "selection", root / "id", root / "job.log",
                 root / "hopper.sha256", folder / "check.log"):
        require(path.is_file() and path.resolve() == path)
    require(hashlib.sha256((root/"hopper.sha256").read_bytes()).hexdigest() == "{pin}")
    exp, crop, worker = (root / "selection").read_text().split()
    require(exp == "group-index" and crop == "{crop}"
            and re.fullmatch("worker-([0-9]|10)", worker)
            and not (folder/"input.sha256").exists()
            and not (folder/"input.sha256").is_symlink())
    power = r"(?m)^NVIDIA H100 80GB HBM3,\\s*[0-9.]+,\\s*700(?:\\.0+)? W\\s*$"
    require(re.search(power, (root / "job.log").read_text()))
    result = extract(folder)
    require(result["manifest_sha256"] == "{pin}"
            and result["job_id"] > 9155 and result["crop"] == {crop})
    print(json.dumps(result, allow_nan=False))
except Exception:
    sys.exit("Index probe verification failed")
"""
    compile(source, "index-batch-reader", "exec")
    return source


def validate(folder, data, job, *, crop=768):
    require(type(job) is int and job > 9155 and type(data) is dict)
    fields = dict(
        job_id=job,
        experiment=NAME,
        crop=crop,
        manifest_sha256=manifest(folder, crop=crop),
    )
    require(
        data.keys() == fields.keys() | {"records"}
        and all(type(data[k]) is type(v) and data[k] == v for k, v in fields.items())
    )
    checks = {"__name__": "_index_checks"}
    exec((folder / READER).read_text(), checks)
    checks["group_index"](data["records"], crop)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", nargs="?")
    parser.add_argument("--crop", type=int, choices=(384, 768), default=768)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--validate", type=int)
    args = parser.parse_args()
    if bool(args.worker) == (args.emit or args.validate is not None):
        parser.error("Expected one worker for dry, check or submit only")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "checkout", crop=args.crop)
        if args.emit:
            print(emit(folder, crop=args.crop))
        elif args.validate is not None:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(
                json.dumps(
                    validate(folder, data, args.validate, crop=args.crop),
                    allow_nan=False,
                    indent=2,
                )
            )
        else:
            run(
                folder,
                args.worker,
                "submit" if args.submit else "check" if args.check else "dry",
                crop=args.crop,
            )


if __name__ == "__main__":
    main()
