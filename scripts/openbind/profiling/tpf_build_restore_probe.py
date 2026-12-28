"""Measure verified process startup from private local files on one H100.

worker-N dry-runs the snapshot. --submit worker-N allocates one H100 for at
most 20 minutes. Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB
in the campaign. Check the exported result with --validate JOB locally.
Pass the verified JSON to --report JOB to compare against 9573/9574.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling import tpf_trimul_probe as original
from scripts.openbind.profiling.hopper_checks import CAPTURES, require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-build-restore"
PROBE = "tpf_build_restore.py"


def stage(root):
    from scripts.openbind.profiling import tpf_build_restore as restore

    # Reuse the single-H100 job checks. Exclude all training hooks, captures
    # and multiplication kernels from the submitted tarball.
    folder = original.stage(Path(root))
    require(original.manifest(folder) == joint.MANIFEST_9707)
    require(restore.PINS == rerun.TPF_JOINT_TEXT)
    paths = rerun.tpf_joint_files(rerun.HERE)
    names = ["tpf_tune_sr.py", "hopper_attention.py"]
    for src in [*paths, rerun.HERE / PROBE]:
        if src.name in ("hopper_checks.py", "tpf_joint_route.py", "tpf_tune_sr.py"):
            continue
        dst = folder / src.name
        require(
            src.resolve(strict=True) == src
            and src.is_file()
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
        names.append(src.name)

    files = (original.FILES, " ".join(names), 1)
    replace(folder / "hopper_probe.sh", joint.SHELL, [(original.NAME, NAME, 1), files])
    replace(
        folder / "hopper.sbatch",
        joint.BATCH,
        [
            (original.NAME, NAME, 1),
            ("$base/trimul.", "$base/restore.", 1),
            (
                'python -B -m scripts.openbind.profiling.tpf_trimul "$scratch"',
                'export OF3_TPF_RESTORE="$scratch"\n'
                "python -B -m scripts.openbind.profiling.tpf_build_restore",
                1,
            ),
        ],
    )
    replace(
        folder / "hopper_checks.py",
        joint.READER,
        [
            (original.NAME, NAME, 2),
            files,
            # The shared builder imports the hash for 8138 at module load.
            # Its tensor input is neither staged nor read.
            ("SOURCES = ", f"CAPTURES = {{8138: {CAPTURES[8138]!r}}}\nSOURCES = ", 1),
            ("import tpf_trimul\n", "import tpf_build_restore\n", 1),
            ("tpf_trimul.validate(row)", "tpf_build_restore.validate(row)", 1),
        ],
    )
    return folder


_runner = joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
manifest, run = _runner.manifest, _runner.run
emit, validate = _runner.emit, _runner.validate


def report(folder, data, job):
    from scripts.openbind.profiling import stack_build_clock as clock

    validate(folder, data, job)
    history = clock.validate(
        json.loads(
            (clock.ROOT / "stack-build-clock.json").read_bytes(),
            object_pairs_hook=unique,
        )
    )
    a, b = history[-2:]
    budget = (a["allocation_s"] - a["before_step_s"]) - (
        b["allocation_s"] - b["before_step_s"]
    )
    rows = data["restores"]
    times = [r["stage_s"] for r in rows]
    size = sum(data["file_bytes"].values()) / 2**20
    lines = [
        "# Local startup of the two attention kernels",
        "",
        f"[Job {job}](tpf-build-restore.json) ran one cold build and five "
        "restores within a single allocation on one H100. Each restore used "
        f"a new local directory and a new Python process. The {size:.2f} MiB "
        "payload included two private extensions and their manifest. Each "
        "copy matched all three file hashes and the prior CUDA instructions.",
        "",
        f"The cold process took {data['cold_build_s']:.2f} s. "
        f"The parent then spent {data['cold_verify_s']:.3f} s verifying "
        "the originals. Both costs were paid once in this test.",
        "",
        "| Trial | Stage and check (s) | Fresh process (s) | Torch and GPU (s) "
        "| Extra hash check (s) | Verified import (s) |",
        "|---|---:|---:|---:|---:|---:|",
        *(
            f"| {r['trial']} | {r['stage_s']:.4f} | {r['process_s']:.4f} | "
            f"{r['init_s']:.4f} | {r['verify_s']:.4f} | {r['load_s']:.4f} |"
            for r in rows
        ),
        "",
        "The last three columns are inside the fresh process. It also includes "
        "interpreter startup and shutdown. Training already paid for rank "
        "initialization and verified imports in [both jobs](stack-build-clock.md).",
        "",
        f"Median local staging was {median(times):.4f} s and the maximum was "
        f"{max(times):.4f} s. Including the extra rank hash check, "
        f"{sum(r['stage_s'] + r['verify_s'] < budget for r in rows)}/5 "
        f"trials fit the estimated {budget} s margin for 200 updates. "
        "The margin assumes both builds are removed and all other costs "
        "are unchanged. It excludes any cost of establishing a trusted source "
        "between jobs.",
        "",
        "These timings cover a local copy with warm filesystem caches. "
        "They do not measure concurrent rank launches, shared storage, or "
        "training throughput. All generated libraries were discarded.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        with tempfile.TemporaryDirectory() as tmp:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(report(stage(Path(tmp) / "checkout"), data, int(sys.argv[2])))
    else:
        _runner.main()
