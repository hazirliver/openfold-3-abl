"""Compare eight fresh H100 processes with and without a shared local load.

One verified build, one checked copy, three matched pairs. All files stay
under an empty OF3_TPF_RESTORE in this job's local TMPDIR. Rank order follows
the scheduler's visible-device list. Only relative intervals leave the job.
"""

import hashlib
import json
import os
import re
import select
import signal
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from scripts.openbind.profiling import tpf_build_restore as cold

PINS = cold.PINS
FROZEN = "4dbd3a81e411be43ec7b9a50b3e2117fac2e015e14d54bcf2048c8828912463c"
N = 8
ORDERS = (("init", "load"), ("load", "init"), ("init", "load"))
UUID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
require, seconds = cold._require, cold._seconds


def _times(arm, loading):
    require(
        type(arm) is dict
        and arm.keys() == {"wall_s", "workers"}
        and type(arm["workers"]) is list
        and len(arm["workers"]) == N
    )
    wall = seconds(arm["wall_s"], cold.WARM)
    intervals = []
    for w in arm["workers"]:
        require(
            type(w) is dict
            and w.keys() == {"start_s", "init_s", "wait_s", "verify_s", "load_s"}
        )
        start = seconds(w["start_s"])
        ready = start + seconds(w["init_s"])
        release = ready + seconds(w["wait_s"])
        if loading:
            begin = release + seconds(w["verify_s"])
            end = begin + seconds(w["load_s"])
        else:
            require(
                type(w["verify_s"]) is type(w["load_s"]) is float
                and w["verify_s"] == w["load_s"] == 0
            )
            begin = end = release
        require(end < wall)
        intervals.append((start, ready, release, begin, end))
    starts, ready, release, begin, end = zip(*intervals, strict=True)
    # All eight lifetimes intersect. A load trial must also show a common
    # interval inside the verified loader, independent of launch skew.
    require(max(starts) < min(ready) and max(ready) < min(release))
    if loading:
        require(max(begin) < min(end))
    return wall


def validate(row):
    """Strict, stdlib-only verification of anonymous matched time intervals."""
    require(
        type(row) is dict
        and row.keys()
        == {
            "version",
            "crop",
            "text_sha256",
            "file_sha256",
            "file_bytes",
            "cold_build_s",
            "cold_verify_s",
            "stage_s",
            "trials",
        }
        and type(row["version"]) is type(row["crop"]) is int
        and (row["version"], row["crop"]) == (1, 768)
        and row["text_sha256"] == PINS
        and type(row["trials"]) is list
        and len(row["trials"]) == len(ORDERS)
    )
    cold._hashes(row["file_sha256"])
    sizes = row["file_bytes"]
    require(
        type(sizes) is dict
        and sizes.keys() == cold.FILES.keys()
        and all(type(size) is int and 0 < size <= 2**29 for size in sizes.values())
    )
    elapsed = (
        seconds(row["cold_build_s"], cold.COLD)
        + seconds(row["cold_verify_s"])
        + seconds(row["stage_s"])
    )
    for i, trial in enumerate(row["trials"], 1):
        require(
            type(trial) is dict
            and trial.keys() == {"trial", "order", "init", "load"}
            and type(trial["trial"]) is int
            and trial["trial"] == i
            and trial["order"] == list(ORDERS[i - 1])
        )
        elapsed += _times(trial["init"], False) + _times(trial["load"], True)
    require(elapsed <= cold.LIMIT)
    return row


def _devices():
    env = os.environ
    devices = tuple(env.get("CUDA_VISIBLE_DEVICES", "").split(","))
    require(
        re.fullmatch("[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        and env.get("SLURM_JOB_NUM_NODES") == env.get("SLURM_NTASKS") == "1"
        and env.get("SLURM_GPUS_ON_NODE") == "8"
        and len(devices) == len(set(d.lower() for d in devices)) == N
        and (
            all(re.fullmatch("0|[1-9][0-9]*", d) for d in devices)
            or all(re.fullmatch("GPU-" + UUID, d) for d in devices)
        )
    )
    return devices


def _verify_shared(folder, hashes):
    # Concurrent reads can change st_atime between lstat and fstat. Match
    # the open file to its path and check immutable metadata and every byte.
    cold._hashes(hashes)
    require({p.name for p in folder.iterdir()} == set(cold.FILES.values()))
    for key, name in cold.FILES.items():
        path = folder / name
        before = path.lstat()
        require(
            stat.S_ISREG(before.st_mode)
            and before.st_uid == os.getuid()
            and before.st_nlink == 1
            and stat.S_IMODE(before.st_mode) == 0o400
            and 0 < before.st_size <= 2**29
        )
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), "rb") as f:
            require(os.path.samestat(os.fstat(f.fileno()), before))
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[key])
            after = path.lstat()
            require(
                os.path.samestat(before, after)
                and before.st_ctime_ns == after.st_ctime_ns
            )


def _worker():
    """Private two-barrier protocol. Parent supplies hashes, never a path."""
    folder = cold.builder._private(Path.cwd())
    require(folder.parent.parent == cold._root() and folder.name == "shared")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    start = perf_counter()
    import torch

    require(
        torch.cuda.device_count() == 1
        and torch.__version__ == cold.builder.joint.PROTOCOL["torch"]
    )
    torch.cuda.set_device(0)
    require(
        torch.cuda.get_device_name() == cold.builder.joint.PROTOCOL["gpu"]
        and torch.cuda.get_device_capability() == (9, 0)
    )
    identity = (
        str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
    )
    require(re.fullmatch(UUID, identity) and int(identity.replace("-", ""), 16) > 0)
    require(visible.isdecimal() or visible.lower() == "gpu-" + identity)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    ready = perf_counter()
    os.write(1, hashlib.sha256(identity.encode()).hexdigest().encode())
    hashes = json.loads(sys.stdin.readline(), object_pairs_hook=cold._unique)
    released = perf_counter()
    if hashes is not None:
        _verify_shared(folder, hashes)
    verified = perf_counter()
    os.write(1, b"ok")
    require(sys.stdin.readline() == "go\n")
    begin = perf_counter()
    if hashes is not None:
        modules = cold.builder.load(folder=folder, require_pinned=True)
        torch.cuda.synchronize()
        require(
            tuple(m.__name__ for m in modules) == tuple(cold.builder.NAMES.values())
        )
    done = perf_counter()
    print(
        json.dumps(
            dict(
                start_s=start,
                init_s=ready - start,
                wait_s=(released - ready) + (begin - verified),
                verify_s=verified - released if hashes is not None else 0.0,
                load_s=done - begin if hashes is not None else 0.0,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def _spawn(folder, device):
    src = Path(__file__).resolve().parents[3]
    code = (
        f"import sys; sys.path.insert(0,{str(src)!r}); "
        "from scripts.openbind.profiling.tpf_parallel_restore import _worker; _worker()"
    )
    return subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", code],
        env=os.environ | {"CUDA_VISIBLE_DEVICES": device},
        cwd=folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _receive(child, end):
    # One short atomic pipe write per worker per barrier. Never wait for a
    # newline from a child that may have failed during CUDA initialization.
    ready, _, _ = select.select([child.stdout], [], [], cold._timeout(end, cold.WARM))
    if not ready:
        raise TimeoutError("Private load barrier")
    return os.read(child.stdout.fileno(), 128)


def _wave(folder, devices, hashes, expected, deadline):
    start = perf_counter()
    end = min(deadline, start + cold.WARM)
    children, rows = [], []
    with ExitStack() as stack:
        try:
            for device in devices:
                children.append(stack.enter_context(_spawn(folder, device)))
            tags = tuple(_receive(child, end) for child in children)
            require(
                len(set(tags)) == N
                and all(re.fullmatch(b"[0-9a-f]{64}", tag) for tag in tags)
                and (expected is None or tags == expected)
            )
            request = json.dumps(hashes).encode() + b"\n"
            for child in children:
                require(os.write(child.stdin.fileno(), request) == len(request))
            for child in children:
                require(_receive(child, end) == b"ok")
            for child in children:
                require(os.write(child.stdin.fileno(), b"go\n") == 3)
            for child in children:
                raw, _ = child.communicate(timeout=cold._timeout(end, cold.WARM))
                require(child.returncode == 0)
                row = json.loads(raw, object_pairs_hook=cold._unique)
                row["start_s"] -= start
                rows.append(row)
        except BaseException:
            for child in children:
                if child.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
            raise
    arm = dict(wall_s=perf_counter() - start, workers=rows)
    _times(arm, hashes is not None)
    return arm, tags


def run():
    end = perf_counter() + cold.LIMIT
    root = cold._root()
    require(
        not any(root.iterdir())
        and hashlib.sha256(Path(cold.__file__).read_bytes()).hexdigest() == FROZEN
    )
    devices = _devices()
    with (
        tempfile.TemporaryDirectory(dir=root) as temp,
        patch.dict(
            os.environ,
            CUDA_CACHE_PATH=f"{temp}/cuda-cache",
            XDG_CACHE_HOME=f"{temp}/cache",
        ),
    ):
        for cache in ("cuda-cache", "cache"):
            (Path(temp) / cache).mkdir(mode=0o700)
        source, target = Path(temp) / "cold", Path(temp) / "shared"
        source.mkdir(mode=0o700)
        # The frozen isolated compiler child must see exactly one allocated GPU.
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices[0]):
            built, build_s = cold._process(source, None, end)
        start = perf_counter()
        require(type(built) is dict and built.keys() == {"file_sha256"})
        hashes = built["file_sha256"]
        cold._hashes(hashes)
        pinned = cold._snapshot(source, hashes)
        cold._inspect(source, end)
        verify_s = perf_counter() - start
        start = perf_counter()
        target.mkdir(mode=0o700)
        cold._stage(source, target, pinned, hashes, end)
        stage_s = perf_counter() - start
        trials = []
        expected = None
        for i, order in enumerate(ORDERS, 1):
            trial = dict(trial=i, order=list(order))
            for key in order:
                trial[key], expected = _wave(
                    target, devices, hashes if key == "load" else None, expected, end
                )
            trials.append(trial)
        require(cold._snapshot(target, hashes) == pinned)
    require(not any(root.iterdir()) and perf_counter() < end)
    return validate(
        dict(
            version=1,
            crop=768,
            text_sha256=dict(PINS),
            file_sha256=hashes,
            file_bytes={k: len(body) for k, body in pinned.items()},
            cold_build_s=build_s,
            cold_verify_s=verify_s,
            stage_s=stage_s,
            trials=trials,
        )
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 1)
        print(json.dumps(run(), allow_nan=False), flush=True)
    except cold._ChildFailure as exc:
        sys.exit(str(exc))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        sys.exit(f"Parallel restore failed ({type(exc).__name__}, line {tb.tb_lineno})")
