"""Rehearse one build with worker-N or use --submit worker-N for ten minutes.

Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB in the campaign.
Pipe the result through --validate JOB locally. This job runs no training.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_stack_combo_probe as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-parallel-build"
PROBE = "tpf_parallel_build.py"
PRIOR = "49723422ce216653e8c2a18d4ffc3c5aefc8a76b923f62a72adf1de53852db53"
SHELL = "fdb8ff99942c0bb37aaea160c650852e1f57a53427c67179cbb11ac1576d6469"
BATCH = "5b2f5193bc26f60b7788185ec356b1cd2de445f6540e130ad1bf272ae5f6f7bb"
READER = "6fb63cc029f2aa53db6ea5f0b6c04a4827f85bc79e0de4ffd1ecc2c92497d6bf"
WRAPPERS = "fd11a7a8df75eaaa01fdd1c5a78752cfa731d9fa493ca9f25190bdf4270ecccd"
IMPORTS = """from scripts.openbind.profiling import tpf_parallel_build as probe
if (Path(probe.__file__) != expected.with_name("tpf_parallel_build.py")
        or not callable(probe.validate) or len(probe.ORDER) != 8):
    raise SystemExit("Unexpected parallel build imports")
"""


def stage(root):
    folder = base.stage(root)
    require(base.manifest(folder) == PRIOR)
    src, dst = rerun.HERE / PROBE, folder / PROBE
    require(
        src.resolve(strict=True) == src
        and src.is_file()
        and not dst.exists()
        and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    label = (base.NAME, NAME, 1)
    files = (base.PROBE, base.PROBE + " " + PROBE, 1)
    limit = ("--time=00:20:00", "--time=00:10:00", 1)
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            label,
            limit,
            (base.PROBE + ")", base.PROBE + " " + PROBE + ")", 1),
            ("PY\nfind openfold3 scripts", IMPORTS + "PY\nfind openfold3 scripts", 1),
        ],
    )
    batch = folder / "hopper.sbatch"
    text = batch.read_text()
    launch = text[text.index("scratch=$(mktemp") : text.index(" | tee check.log")]
    replace(
        batch,
        BATCH,
        [
            label,
            limit,
            (launch, "python -B -m scripts.openbind.profiling.tpf_parallel_build", 1),
        ],
    )
    reader = folder / "hopper_checks.py"
    text = reader.read_text()
    orig = text[
        text.index('    proof = folder / "build.log"') : text.index(
            "    return dict(**result"
        )
    ]
    replace(
        reader,
        READER,
        [
            (base.NAME, NAME, 2),
            files,
            (orig, "    require(int(job) > 9837)\n", 1),
            ("import tpf_stack_combo\n", "import tpf_parallel_build\n", 1),
            ("tpf_stack_combo.validate(row)", "tpf_parallel_build.validate(row)", 1),
        ],
    )
    return folder


_runner = base.stack.build.joint._private_runner()
_dry, _validate = _runner.manifest, _runner.validate


def manifest(folder, worker="worker-0"):
    with patch.multiple(base, WRAPPERS=WRAPPERS, _dry=_dry):
        return base.manifest(folder, worker)


def validate(folder, data, job):
    require(type(job) is int and job > 9837)
    return _validate(folder, data, job)


_runner.NAME, _runner.stage, _runner.__doc__ = NAME, stage, __doc__
_runner.manifest, _runner.validate = manifest, validate
emit, run, main = _runner.emit, _runner.run, _runner.main


def report(folder, data, job):
    from scripts.openbind.profiling import tpf_parallel_budget

    validate(folder, data, job)
    root = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    calls = data["commands"]
    overlap = min(r["end_s"] for r in calls) - max(r["start_s"] for r in calls)
    durations = [r["end_s"] - r["start_s"] for r in calls]
    lines = [
        "# Compiling the four Hopper extensions in parallel",
        "",
        f"[Job {job}](tpf-parallel-build.json) used eight CPUs on a single H100 "
        "worker. The probe compiled each source twice in private scratch, checked "
        "both copies against instruction hashes from [9556](tpf-joint-build-768.json) "
        "and [9711](tpf-tri-build-768.json) and imported the four selected files.",
        "",
        "| Stage | Wall seconds |",
        "|---|---:|",
        f"| Torch import, device setup, sources and commands | {data['ready_s']:.3f} |",
        f"| Eight compilers | {data['wave_s']:.3f} |",
        f"| Original checks and publication | {data['publish_s']:.3f} |",
        f"| Start a fresh interpreter and recheck imports | {data['load_s']:.3f} |",
        f"| Total | {data['elapsed_s']:.3f} |",
        "",
        f"All eight process lifetimes overlapped for {overlap:.2f} s. "
        f"They used {data['cpu_s']:.2f} CPU s in {data['wave_s']:.2f} wall s "
        f"({data['cpu_s'] / data['wave_s']:.2f} CPU cores on average). "
        "Timings exclude shell staging and builder interpreter startup. The final "
        "check includes the new interpreter's startup and exit. No training ran "
        "and the job retained no binaries.",
        "",
        "| Extension | First build s | Second build s |",
        "|---|---:|---:|",
    ]
    for i, r in enumerate(calls[:4]):
        lines.append(f"| {r['role']} | {durations[i]:.3f} | {durations[i + 4]:.3f} |")
    lines.extend(["", tpf_parallel_budget.report(root, data["elapsed_s"]).rstrip()])
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "checkout"), data, int(sys.argv[2])))
    else:
        main()
