"""Stage the synthetic 48-block comparison with two independent builds.

Use worker-N locally or --submit worker-N for one 20-minute H100 allocation.
Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB in the campaign,
then send the JSON to --validate JOB in the original checkout.
"""

import hashlib
import json
import shutil
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_stack_probe as stack
from scripts.openbind.profiling.hopper_checks import CAPTURES, require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-stack-combo"
PROBE = "tpf_stack_combo.py"
PRIOR = "70d96a99b646aa4ca1eabcd8ad70b83234f1e81645b43712d50dd914b2cb6bbb"
CALIBRATION = "c3bdb99cd6daf5393c33b8d42793da62e1fd80b853be743ad20ccf3a5209fda9"
TIMING = "b566d886f43f3ed549cfb4a70d9d3d18fb582b27ccc2806efeb3d97a40f5c589"
SHELL = "0865a007aceddae253bc4d25bbed5fec41e9beed0928136a89114575971eb0d6"
BATCH = "9cd5081d83d816d00ae27b47bf7d7869147e8d10f2994657cf47e68d640cae20"
READER = "04dd476fd63f6dc052f3afddc1477140b4ed3edcbd7be6a67f8d81cf4af55384"
WRAPPERS = "9da4823969cae669315f182c42b46e9ca3d2627d078e2f550ea8a4082295dd18"


def calibration():
    """Bind the attention pins to the independent two-copy calibration."""
    path = stack.graph.HISTORY.with_name("tpf-joint-build-768.json")
    require(path.resolve(strict=True) == path and rerun.sha(path) == CALIBRATION)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    (row,) = data["records"]
    require(
        data["job_id"] == 9556
        and data["experiment"] == "tpf-joint-build"
        and data["crop"] == 768
        and row["text_sha256"] == rerun.TPF_JOINT_TEXT
    )
    from scripts.openbind.profiling import tpf_joint_build

    return tpf_joint_build.validate(row)


IMPORTS = """from scripts.openbind.profiling import tpf_stack_combo
expected = Path.cwd()/"scripts/openbind/profiling/tpf_stack_combo.py"
if (Path(tpf_stack_combo.__file__) != expected
        or tpf_stack_combo.ATTENTION_PINS != <PINS>
        or not callable(tpf_stack_combo.validate)):
    raise SystemExit("Unexpected combined probe or attention pins")
"""

CHECK_BUILD = """    attention = folder / "attention-build.log"
    require(attention.is_file() and not attention.is_symlink())
    from scripts.openbind.profiling import tpf_joint_build
    receipt = json.loads(attention.read_bytes(), object_pairs_hook=unique)
    tpf_joint_build.validate(receipt, expected=<PINS>)
"""


def stage(root):
    folder = stack.stage(Path(root))
    require(stack.manifest(folder) == PRIOR)
    joint = rerun.tpf_joint_files(rerun.HERE)
    pins = calibration()["text_sha256"]
    timing = rerun.HERE / "tpf_joint_timing.py"
    require(rerun.sha(timing) == TIMING)
    extra = []
    for src in (*joint, timing, rerun.HERE / PROBE):
        if src.name in ("hopper_checks.py", "tpf_tune_sr.py"):
            continue
        dst = folder / src.name
        require(
            src.resolve(strict=True) == src
            and src.is_file()
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
        extra.append(src.name)

    files = " ".join((stack.PROBE, *extra))
    label = (stack.NAME, NAME, 1)
    imports = IMPORTS.replace("<PINS>", repr(pins))
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            label,
            (stack.PROBE + ")", files + ")", 1),
            ("PY\nfind openfold3 scripts", imports + "PY\nfind openfold3 scripts", 1),
        ],
    )
    start = "python -B -m scripts.openbind.profiling."
    expected = f"{pins['forward']} {pins['backward']}"
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [
            label,
            (
                start + "tpf_stack | tee check.log",
                'joint=$(mktemp -d "$base/attention.XXXXXXXX")\n'
                'export OF3_TPF_JOINT="$joint"\n'
                f"{start}tpf_joint_build --expect {expected} >attention-build.log\n"
                f"{start}tpf_stack_combo | tee check.log",
                1,
            ),
        ],
    )
    marker = "    return dict(**result, **payload(rows[0]))"
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (stack.NAME, NAME, 2),
            (stack.PROBE, files, 1),
            # The attention builder imports this identifier. No capture is staged.
            ("SOURCES = ", f"CAPTURES = {{8138: {CAPTURES[8138]!r}}}\nSOURCES = ", 1),
            ("import tpf_stack\n", "import tpf_stack_combo\n", 1),
            ("tpf_stack.validate(row)", "tpf_stack_combo.validate(row)", 1),
            (marker, CHECK_BUILD.replace("<PINS>", repr(pins)) + marker, 1),
        ],
    )
    return folder


_runner = stack.build.joint._private_runner()
_dry, _validate = _runner.manifest, _runner.validate


def manifest(folder, worker="worker-0"):
    """Check all three wrappers before using their staged source list."""
    guards = stack.graph.GUARDS
    require(all((folder / n).resolve(strict=True) == folder / n for n in guards))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in guards)
    require(hashlib.sha256(index.encode()).hexdigest() == WRAPPERS)
    (line,) = [
        s
        for s in (folder / "hopper_probe.sh").read_text().splitlines()
        if s.startswith("files=(")
    ]
    _, _, *names = line.removeprefix("files=(").removesuffix(")").split()
    files = [(rerun.HERE / n, folder / n) for n in names]
    files.append((rerun.HERE.parent / "turbo.py", folder.parent / "turbo.py"))
    require(rerun.sha(folder.parent / "turbo.py") == stack.TURBO)
    for src, dst in files:
        require(
            src.resolve(strict=True) == src
            and dst.resolve(strict=True) == dst
            and rerun.sha(src) == rerun.sha(dst)
        )
    return _dry(folder, worker)


def validate(folder, data, job):
    require(type(job) is int and job > stack.prefix.CAL)
    return _validate(folder, data, job)


_runner.NAME = NAME
_runner.stage, _runner.manifest, _runner.validate = stage, manifest, validate
_runner.__doc__ = __doc__
run, emit, main = _runner.run, _runner.emit, _runner.main

if __name__ == "__main__":
    main()
