"""Measure startup of the four verified Hopper extensions in a single allocation.

Only this job's compiler can populate the private source. Never import a
pre-existing library or trust an artifact's own hashes as authorization.
The controller retains an independent digest through all fresh processes.
"""

import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic_ns

ORDER = ("init", "load", "load", "init", "init", "load", "load", "init")


def require(ok):
    if not ok:
        raise ValueError("Invalid extension measurement")


def stamp(root):
    """Bind paths and full file content, including host code and manifests."""
    digest = hashlib.sha256()
    paths = list(sorted(root.glob("*/*")))
    require(root.resolve(strict=True) == root and len(paths) == 6)
    for p in paths:
        st = p.lstat()
        require(
            p.resolve(strict=True) == p
            and st.st_nlink == 1
            and stat.S_ISREG(st.st_mode)
            and stat.S_IMODE(st.st_mode) == 0o400
            and st.st_uid == os.getuid()
            and 0 < st.st_size <= 2**29
        )
        digest.update(p.relative_to(root).as_posix().encode() + b"\0")
        with p.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def verify(root, expected):
    from scripts.openbind.profiling import rerun
    from scripts.openbind.profiling import tpf_dual_build as dual

    require(stamp(root) == expected)
    return dual._verify(root, rerun.TPF_JOINT_TEXT)


def worker(arm, folder):
    import torch

    from scripts.openbind.profiling import tpf_dual_build as dual

    rank = int(os.environ["SLURM_LOCALID"])
    require(
        0 <= rank < 8
        and int(os.environ["SLURM_PROCID"]) == rank
        and torch.cuda.device_count() == 8
    )
    torch.cuda.set_device(rank)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    start = monotonic_ns()
    if arm == "load":
        verify(dual._root(), os.environ["APPROVED_JOB_DIGEST"])
        checked = monotonic_ns()
        require(len(dual.load()) == len(dual.multiplication()) == 2)
        torch.cuda.synchronize()
    else:
        require(arm == "init")
        checked = start
    end = monotonic_ns()
    with (folder / str(rank)).open("x") as f:
        json.dump([rank, checked - start, end - checked], f)


def measure(scratch, target, approved):
    os.environ["OF3_TPF_JOINT"] = str(target)
    os.environ["APPROVED_JOB_DIGEST"] = approved
    samples = []
    for arm in ORDER:
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            calls = [
                "srun",
                "-N1",
                "-n8",
                "--ntasks-per-node=8",
                "-c8",
                "--mpi=none",
                "--gpu-bind=none",
                "--cpu-bind=cores",
                "--kill-on-bad-exit=1",
                sys.executable,
                "-B",
                __file__,
                arm,
                name,
            ]
            start = monotonic_ns()
            subprocess.run(calls, check=True, timeout=120)
            finish = monotonic_ns()
            ranks = [json.loads((Path(name) / str(i)).read_bytes()) for i in range(8)]
            require([i for i, _, _ in ranks] == list(range(8)))
            samples.append(
                dict(
                    arm=arm,
                    wall_s=(finish - start) / 1e9,
                    verify_ms=[v / 1e6 for _, v, _ in ranks],
                    load_ms=[v / 1e6 for _, _, v in ranks],
                )
            )
    return samples


def main():
    from scripts.openbind.profiling import rerun
    from scripts.openbind.profiling import tpf_concurrent_build as builder
    from scripts.openbind.profiling import tpf_dual_build as dual

    job = int(os.environ["SLURM_JOB_ID"])
    scratch = dual.attention._private(os.environ["TMPDIR"])
    source = Path(tempfile.mkdtemp(dir=scratch))
    os.environ["OF3_TPF_JOINT"] = str(source)
    start = monotonic_ns()
    subprocess.run([sys.executable, "-B", __file__, "build"], check=True, timeout=420)
    end = monotonic_ns()
    cold = builder.validate(
        builder._read(scratch / "concurrent-build.json"), rerun.TPF_JOINT_TEXT, job
    )
    approved = stamp(source)
    require(verify(source, approved) == builder._read(scratch / "joint-build.json"))
    target = scratch / "restored"
    a = monotonic_ns()
    shutil.copytree(source, target, copy_function=shutil.copy2)
    verify(target, approved)
    b = monotonic_ns()
    samples = measure(scratch, target, approved)
    result = dict(
        job=job,
        cold_s=(end - start) / 1e9,
        restore_verified_ms=(b - a) / 1e6,
        pipeline_s=cold["pipeline"]["elapsed_s"],
        samples=samples,
    )
    validate(result)
    with Path("metrics.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


def validate(row):
    require(
        0 < row["pipeline_s"] < row["cold_s"] < 450
        and 0 < row["restore_verified_ms"] < 60000
    )
    for arm, r in zip(ORDER, row["samples"], strict=True):
        require(r["arm"] == arm and 0 < r["wall_s"] < 130)
        require(len(r["verify_ms"]) == len(r["load_ms"]) == 8)
        for check, load in zip(r["verify_ms"], r["load_ms"], strict=True):
            require(all(math.isfinite(x) for x in (check, load)))
            require(
                (check > 0 if arm == "load" else check == 0)
                and 0 < load < r["wall_s"] * 1000
            )
    return row


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "build":
        from scripts.openbind.profiling import rerun
        from scripts.openbind.profiling import tpf_concurrent_build as builder

        builder.run(
            Path(os.environ["TMPDIR"]),
            rerun.TPF_JOINT_TEXT,
            int(os.environ["SLURM_JOB_ID"]),
            monotonic_ns(),
        )
    else:
        worker(sys.argv[1], Path(sys.argv[2]))
