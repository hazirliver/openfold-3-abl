"""Private 10010 compiler process for a one-node 9799 shadow rehearsal.

The launcher owns readiness, failure handling and final scratch cleanup.
This process may narrow its own affinity and visibility. Never invoke main
inside a training process. Use summary() to omit the host clock origin.
"""

import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from time import monotonic_ns

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_dual_build as dual
from scripts.openbind.profiling.hopper_checks import require, unique

FILES = ("tpf_concurrent_build.py", "tpf_concurrent_payload.py")
SOURCE = "fb59af172dfa71d29f328b8cb3bcc78a74ad949fcb43d4320d3a66a4f110938a"
CONTROL = "4d1c1460f1f5ab3cff3bdf3da5c386a0861875e5f2759dc2c12f26c349c90c2d"
MANIFEST = "f8390a4aa836b43b310a4bc45b6a1ae09b66d76e4ef3c5b6cd6976c76136841d"
PAYLOAD = "7e938024fb6a7c9b4cc8a17154abee40c27e90632f966b8cbbc6b6adda7408fd"
STAMPS = ("start_ns", "build_start_ns", "build_end_ns", "published_ns")
SCOPE = dict(allocation_threads=64, builder_threads=16, builder_cores=8, visible_gpus=1)


def _file(path):
    require(path.resolve(strict=True) == path and path.is_file())
    return path


def _read(path):
    return json.loads(_file(path).read_bytes(), object_pairs_hook=unique)


def _prior(root):
    """Recreate the exact 10010 module only in a local rehearsal checkout."""
    from scripts.openbind.profiling import tpf_parallel_pipeline_probe as probe

    path = (
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/tpf-parallel-pipeline.json"
    )
    require(rerun.sha(_file(path)) == CONTROL)
    row = _read(path)
    folder = probe.stage(root)
    require(
        row["job_id"] == 10010
        and row["manifest_sha256"] == probe.manifest(folder) == MANIFEST
    )
    source = _file(folder / probe.PROBE)
    require(rerun.sha(source) == SOURCE)
    return source, {k: row[k]["text_sha256"] for k in dual.BUILDERS}


def stage(folder):
    """Extend a 9799 private checkout before its final helper hashes are taken."""
    from scripts.openbind.profiling.snapshot_edits import replace

    require(folder.resolve(strict=True) == folder and folder != rerun.HERE)
    for name in FILES:
        require(not os.path.lexists(folder / name))
    # 9799 reserves tpf_joint_build for the paired adapter. Its attention
    # implementation has the name tpf_attn_build and identical source bytes.
    for local, name in (
        ("tpf_joint_build", "tpf_attn_build"),
        ("tpf_tri_build", "tpf_tri_build"),
    ):
        require(
            rerun.sha(_file(folder / f"{name}.py"))
            == rerun.sha(_file(rerun.HERE / f"{local}.py"))
        )
    payload = folder / FILES[1]
    with tempfile.TemporaryDirectory() as tmp:
        source, pins = _prior(Path(tmp) / "source")
        shutil.copyfile(source, payload)
    bindings = f"""_pins = dual._pins(rerun.TPF_JOINT_TEXT)
require(_pins == {pins!r})
require(dual.attention is attention and dual.triangle is triangle)
for _path, _name in (
    (__file__, "tpf_concurrent_payload.py"),
    (attention.__file__, "tpf_attn_build.py"),
    (triangle.__file__, "tpf_tri_build.py"),
    (dual.__file__, "tpf_dual_build.py"),
    (rerun.__file__, "rerun.py"),
):
    require(Path(_path).resolve(strict=True) == Path(_path) == rerun.HERE / _name)
"""
    replace(
        payload,
        SOURCE,
        [
            (
                "import tpf_joint_build as attention",
                "import tpf_attn_build as attention",
                1,
            ),
            (
                "import tpf_stack_combo as combo",
                "import rerun, tpf_dual_build as dual",
                1,
            ),
            ("SR = attention.sr", bindings + "\nSR = attention.sr", 1),
            ("combo.ATTENTION_PINS", '_pins["attention"]', 2),
            ("combo.base.PINS", '_pins["multiplication"]', 3),
            # The coordinator owns the isolated group. Keep even detached
            # compiler grandchildren in it until the last child exits.
            ("start_new_session=True,", "start_new_session=False,", 1),
            ("os.killpg(proc.pid, signal.SIGKILL)", "proc.kill()", 1),
            (
                "scripts.openbind.profiling.tpf_parallel_build",
                "scripts.openbind.profiling.tpf_concurrent_payload",
                1,
            ),
            (
                'os.environ["SLURM_CPUS_PER_TASK"] == "16"',
                'os.environ["SLURM_CPUS_PER_TASK"] == "8"',
                1,
            ),
        ],
    )
    require(rerun.sha(payload) == PAYLOAD)
    shutil.copyfile(_file(rerun.HERE / FILES[0]), folder / FILES[0])
    return FILES


def select(allowed, root=Path("/sys/devices/system/cpu")):
    """Spread eight SMT pairs across the 64 threads already in our mask."""
    require(len(allowed) == 64)
    groups = {}
    for cpu in sorted(allowed):
        folder = root / f"cpu{cpu}" / "topology"
        key = tuple(
            int((folder / field).read_text())
            for field in ("physical_package_id", "core_id")
        )
        require(min(key) >= 0)
        groups.setdefault(key, []).append(cpu)
    pairs = [cpus for cpus in groups.values() if len(cpus) == 2]
    require(len(pairs) >= 8 and max(map(len, groups.values())) == 2)
    return {c for i in range(8) for c in pairs[i * len(pairs) // 8]}, len(groups)


def device(env):
    """Keep one member of the batch allocation in this child alone."""
    devices = env["CUDA_VISIBLE_DEVICES"].split(",")
    uuid = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    require(
        env["SLURM_JOB_NUM_NODES"] == "1"
        and env["SLURM_NTASKS"]
        == env["SLURM_CPUS_PER_TASK"]
        == env["SLURM_GPUS_ON_NODE"]
        == "8"
        and env.get("SLURM_STEP_ID", "batch") == "batch"
        and len(devices) == len(set(d.lower() for d in devices)) == 8
        and (
            all(re.fullmatch("0|[1-9][0-9]*", d) for d in devices)
            or all(re.fullmatch(uuid, d) for d in devices)
        )
    )
    return devices[0]


def restrict():
    require("torch" not in sys.modules)
    gpu = device(os.environ)
    allowed = os.sched_getaffinity(0)
    chosen, count = select(allowed)
    require(len(chosen) == 16 and chosen <= allowed)
    os.sched_setaffinity(0, chosen)
    require(os.sched_getaffinity(0) == chosen)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    return count


def _payload():
    target = rerun.HERE / FILES[1]
    require(rerun.sha(_file(target)) == PAYLOAD)
    from scripts.openbind.profiling import tpf_concurrent_payload

    require(Path(tpf_concurrent_payload.__file__) == target)
    return tpf_concurrent_payload


@lru_cache(maxsize=1)
def _offline():
    """Reuse the unmodified v4 reader when checking receipts in the original tree."""
    with tempfile.TemporaryDirectory() as tmp:
        src, _ = _prior(Path(tmp) / "prior")
        spec = importlib.util.spec_from_file_location("_pipeline_offline", src)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.validate


def _receipts(row, expected):
    return dual.validate({k: row["pipeline"][k] for k in dual.BUILDERS}, expected)


def validate(row, expected, job):
    require(
        type(row) is dict
        and row.keys()
        == {*STAMPS, *SCOPE, "allocation_cores", "pipeline", "version", "job_id"}
        and type(job) is int
        and job > 10010
    )
    for k, v in dict(SCOPE, version=1, job_id=job).items():
        require(type(row[k]) is int and row[k] == v)
    require(
        type(row["allocation_cores"]) is int and 32 <= row["allocation_cores"] <= 56
    )
    require(all(type(row[k]) is int and row[k] > 0 for k in STAMPS))
    start, begin, done, published = (row[k] for k in STAMPS)
    require(start < begin < done < published)
    reader = (
        _payload().validate if os.path.lexists(rerun.HERE / FILES[1]) else _offline()
    )
    data = reader(row["pipeline"])
    require(data["available_cores"] == row["builder_cores"])
    require(data["elapsed_s"] <= (done - begin) / 1e9 + 1e-8)
    _receipts(row, expected)
    return row


def summary(row, expected, job):
    validate(row, expected, job)
    public = {k: v for k, v in row.items() if k not in STAMPS}
    start, begin, done, published = (row[k] for k in STAMPS)
    return dict(
        public,
        setup_s=(begin - start) / 1e9,
        build_s=(done - begin) / 1e9,
        handoff_s=(published - done) / 1e9,
        elapsed_s=(published - start) / 1e9,
    )


def publish(work, target, receipt, expected):
    """Verify the final layout before one atomic rename onto an empty directory."""
    scratch = dual.attention._private(os.environ["TMPDIR"])
    require(dual.attention._private(work).parent == scratch)
    require(
        dual.attention._private(target).parent == scratch and not any(target.iterdir())
    )
    before = target.lstat()
    tree = work / "paired"
    tree.mkdir(mode=0o700)
    for src, dst in (("forward", "attention"), ("input", "multiplication")):
        dual.attention._private(work / src).rename(tree / dst)
    require(dual._verify(tree, expected) == receipt)
    require(os.path.samestat(before, target.lstat()) and not any(target.iterdir()))
    tree.replace(target)
    require(dual._verify(target, expected) == receipt)


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False)


def run(attempt, expected, job, start):
    build = attempt / "joint-build.json"
    clock = attempt / "concurrent-build.json"
    require(not any(os.path.lexists(path) for path in (build, clock)))
    target = dual._root()
    scratch = dual.attention._private(os.environ["TMPDIR"])
    require(target.parent == scratch and not any(target.iterdir()))
    cores = restrict()
    payload = _payload()
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = dual.attention._private(tmp)
        begin = monotonic_ns()
        result = payload.build(work)
        done = monotonic_ns()
        payload.validate(result)
        row = dict(
            version=1,
            job_id=job,
            start_ns=start,
            build_start_ns=begin,
            build_end_ns=done,
            **SCOPE,
            allocation_cores=cores,
            pipeline=result,
        )
        receipt = _receipts(row, expected)
        publish(work, target, receipt, expected)
    _write(build, receipt)
    row["published_ns"] = monotonic_ns()
    _write(clock, validate(row, expected, job))


def main():
    start = monotonic_ns()
    os.umask(0o077)
    root = Path(os.environ["PAIR_ROOT"])
    base = root / "candidate"
    attempt = Path(os.environ["ATTEMPT"])
    require(
        len(sys.argv) == 1
        and Path.cwd() == base / "src"
        and attempt.resolve(strict=True) == attempt
        and attempt.parent == base
        and os.environ["RUN_KEY"] == "candidate-smoke"
        and os.environ["STOP"] == "205"
        and Path.cwd() / "scripts/openbind/profiling" == rerun.HERE
        and Path(__file__) == rerun.HERE / FILES[0]
        and set(FILES) <= set(rerun.TPF_JOINT_FILES)
    )
    plan = _read(root / "plan.json")
    rerun.validate_tpf_joint(plan)
    require(plan["tpf_joint_text"] == rerun.TPF_JOINT_TEXT)
    job = int(os.environ["SLURM_JOB_ID"])
    require(job > 10010)
    run(attempt, plan["tpf_joint_text"], job, start)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Concurrent build failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
