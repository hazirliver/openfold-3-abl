"""Coordinate one 9799 shadow prefix and a private 10010 compiler.

The job is limited to one node. Its monotonic clock is common to the batch
step and all eight ranks. Only relative offsets are exported from the job.
"""

import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from time import monotonic_ns, sleep, time_ns

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_concurrent_build as build
from scripts.openbind.profiling import tpf_dual_build as dual
from scripts.openbind.profiling.hopper_checks import require

MODES = ("serial", "concurrent")
BUILD_LIMIT = 360
POLL = 0.05
MODULE = "scripts.openbind.profiling.tpf_concurrent_build"
RANK_CLOCKS = (
    "entry",
    "arrival",
    "observed",
    "verified",
    "release",
    "install",
    "installed",
)
MASTER_CLOCKS = ("launch", "srun", "ready", "exit")
ARGS = [
    "srun",
    "-N1",
    "-n8",
    "--ntasks-per-node=8",
    "-c8",
    "--mpi=none",
    "--gpu-bind=none",
    "--cpu-bind=cores",
    "--label",
    "--kill-on-bad-exit=1",
    "/bin/bash",
    "-ec",
]
BODY = """
    export TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$SLURM_LOCALID"
    export TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/$SLURM_LOCALID"
    exec bash "$ATTEMPT/tools/rank.sh" "$1"
  """


def _job():
    job = int(os.environ["SLURM_JOB_ID"])
    require(job > 10010 and os.environ["RUN_KEY"] == "candidate-smoke")
    return job


def _signal(state):
    scratch = dual.attention._private(os.environ["TMPDIR"])
    target = Path(os.environ["OF3_TPF_JOINT"])
    # Do not inspect the target during the builder's atomic directory swap.
    require(target.parent == scratch and target.name.startswith("joint."))
    return scratch / (target.name + "." + state)


def _verify():
    receipt = build._read(Path(os.environ["ATTEMPT"]) / "joint-build.json")
    require(dual._verify(dual._root(), rerun.TPF_JOINT_TEXT) == receipt)


def wait(trainer, rank, entry, threads):
    """Wait before the first measured epoch boundary, only in the main rank."""
    arrival = monotonic_ns()
    require(
        trainer.world_size == 8
        and rank == trainer.global_rank == int(os.environ["SLURM_LOCALID"])
        and trainer.global_step == 200
        and 0 <= rank < 8
        and len(threads) == 8
        and set(threads) == os.sched_getaffinity(0)
    )
    ready, failed = _signal("ready"), _signal("failed")
    while not ready.exists():
        require(not failed.exists() and monotonic_ns() - arrival < BUILD_LIMIT * 10**9)
        sleep(POLL)
    observed = monotonic_ns()
    require(
        not failed.exists() and ready.resolve(strict=True) == ready and ready.is_file()
    )
    _verify()
    verified = monotonic_ns()
    trainer.strategy.barrier()
    release = monotonic_ns()
    return dict(
        job=_job(),
        rank=rank,
        threads=sorted(threads),
        entry=entry,
        arrival=arrival,
        observed=observed,
        verified=verified,
        release=release,
    )


def _stop(proc, group=False):
    """Reap a failed step before the batch EXIT trap removes private scratch."""
    if proc is None:
        return
    if group:
        # A timed-out compiler can leave grandchildren even after Python exits.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    elif proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _launch(command, clocks):
    clocks["srun"] = monotonic_ns()
    return subprocess.Popen(command)


def coordinate(mode, command, job, attempt):
    require(mode in MODES)
    ready, failed = _signal("ready"), _signal("failed")
    receipt = attempt / "startup.json"
    require(not any(os.path.lexists(p) for p in (ready, failed, receipt)))
    start = int(os.environ.pop("OF3_COORDINATOR_START_NS"))
    env = dict(os.environ, PATH="/usr/local/cuda/bin:" + os.environ["PATH"])
    compiler = ranks = None
    threads = os.sched_getaffinity(0)
    chosen, _ = build.select(threads)
    clocks = dict(
        mode=mode,
        job=job,
        mask=sorted(threads),
        selected=sorted(chosen),
        wrapper_ns=time_ns() - start,
        launch=monotonic_ns(),
    )
    require(0 < clocks["wrapper_ns"] < 60 * 10**9)
    try:
        compiler = subprocess.Popen(
            [sys.executable, "-B", "-m", MODULE], env=env, start_new_session=True
        )
        if mode == "concurrent":
            ranks = _launch(command, clocks)
        while compiler.poll() is None:
            require(ranks is None or ranks.poll() is None)
            require(monotonic_ns() - clocks["launch"] < BUILD_LIMIT * 10**9)
            sleep(POLL)
        require(compiler.wait() == 0)
        compiler = None
        build.validate(
            build._read(attempt / "concurrent-build.json"), rerun.TPF_JOINT_TEXT, job
        )
        _verify()
        require(ranks is None or ranks.poll() is None)
        clocks["ready"] = monotonic_ns()
        require(clocks["ready"] - clocks["launch"] < BUILD_LIMIT * 10**9)
        ready.touch(mode=0o600, exist_ok=False)
        if mode == "serial":
            ranks = _launch(command, clocks)
        require(ranks.wait() == 0)
        clocks["exit"] = monotonic_ns()
        build._write(receipt, clocks)
    except BaseException:
        try:
            failed.touch(mode=0o600, exist_ok=True)
        finally:
            try:
                _stop(compiler, group=True)
            finally:
                _stop(ranks)
        raise


def export(attempt, job):
    """Strip the node clock origin and logical CPU identifiers before export."""
    master = build._read(attempt / "startup.json")
    require(
        master.keys()
        == {*MASTER_CLOCKS, "mode", "job", "mask", "selected", "wrapper_ns"}
    )
    require(type(master["wrapper_ns"]) is int and 0 < master["wrapper_ns"] < 60 * 10**9)
    require(
        type(master["job"]) is int and master["job"] == job and master["mode"] in MODES
    )
    pipeline = build._read(attempt / "concurrent-build.json")
    allowed = master.pop("mask")
    chosen = master.pop("selected")
    require(
        type(allowed) is type(chosen) is list
        and all(type(x) is int and x >= 0 for x in allowed + chosen)
        and len(allowed) == len(set(allowed)) == 64
        and len(chosen) == len(set(chosen)) == 16
        and set(chosen) < set(allowed)
    )
    ranks = []
    taken = set()
    for i in range(8):
        clock = build._read(attempt / f"rank-{i}/startup.json")
        cpus = clock.pop("threads")
        require(
            clock.keys() == {*RANK_CLOCKS, "rank", "job"}
            and type(clock["job"]) is int
            and clock.pop("job") == job
            and type(clock["rank"]) is int
            and clock.pop("rank") == i
            and type(cpus) is list
            and all(type(x) is int for x in cpus)
            and len(cpus) == len(set(cpus)) == 8
            and taken.isdisjoint(cpus)
            and set(cpus) < set(allowed)
        )
        taken.update(cpus)
        clock["shared_threads"] = len(set(chosen).intersection(cpus))
        ranks.append(clock)
    origin = master["launch"]
    for row, keys in [
        (master, MASTER_CLOCKS),
        (pipeline, build.STAMPS),
        *((r, RANK_CLOCKS) for r in ranks),
    ]:
        for key in keys:
            require(type(row[key]) is int and row[key] >= origin > 0)
            row[key] -= origin
    return dict(master=master, ranks=ranks, builder=pipeline)


def main():
    job = _job()
    mode, command = sys.argv[1], sys.argv[2:]
    base = Path(os.environ["PAIR_ROOT"]) / "candidate"
    attempt = Path(os.environ["ATTEMPT"])
    config = str(base / "runs" / f"compare-turbo-768-{job}" / "runner.yaml")
    require(command == [*ARGS, BODY, "ob0", config])
    require(
        Path.cwd() == base / "src"
        and os.environ["STOP"] == "205"
        and attempt.resolve(strict=True) == attempt
        and attempt.parent == base
        and Path(__file__) == rerun.HERE / "tpf_concurrent_gate.py"
        and Path(__file__).name in rerun.TPF_JOINT_FILES
    )
    build.device(os.environ)
    rerun.validate_tpf_joint(build._read(base.parent / "plan.json"))
    coordinate(mode, command, job, attempt)


if __name__ == "__main__":
    main()
