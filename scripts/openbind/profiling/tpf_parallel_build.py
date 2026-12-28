"""Build the four private H100 extensions twice in one eight-CPU wave.

Only nvcc runs concurrently. Feed each independent file back through the
original builder for inspection and publication. Discard the entire private
working directory at exit. No training, data access or cross-job loads.
"""

import hashlib
import json
import math
import os
import resource
import signal
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint_build as attention
from scripts.openbind.profiling import tpf_stack_combo as combo
from scripts.openbind.profiling import tpf_tri_build as triangle
from scripts.openbind.profiling.hopper_checks import require

SR = attention.sr
BUILDERS = ((attention, combo.ATTENTION_PINS), (triangle, combo.base.PINS))
ROLES = tuple(k for builder, _ in BUILDERS for k in builder.KEYS)
ORDER = tuple((k, i) for i in range(2) for k in ROLES)
TIMEOUT = 240


@dataclass(frozen=True)
class Request:
    folder: Path
    source: str
    command: tuple

    @property
    def binary(self):
        return self.folder / self.command[-1]


def request(root, torch, builder, role, source, copy):
    """Ask the frozen compiler for its command without starting the loader."""
    if builder is attention:
        name, data = source
        arm = f"{role}_{builder.KEYS[role]}"
    else:
        name, data = triangle.out.CUDA, source
        arm = builder.KEYS[role]
    require(hashlib.sha256(data).hexdigest() == builder.SOURCE[role])
    folder = root / f"{role}-{copy}"
    folder.mkdir(mode=0o700)

    class Ready(Exception):
        pass

    def plan(cmd, **kw):
        require(kw["cwd"] == folder and kw["check"] is True)
        require(cmd[0] == SR.NVCC and cmd.count(name) == 1)
        require(cmd[-2:] == ["-o", builder.NAMES[role] + builder.SUFFIX])
        require((folder / name).read_bytes() == data)
        raise Ready(Request(folder, name, tuple(cmd)))

    with patch.multiple(
        SR,
        SOURCE=name,
        ENTRY=builder.ENTRIES[role],
        subprocess=SimpleNamespace(run=plan),
    ):
        try:
            SR.compile_module(folder, arm, data, torch)
        except Ready as result:
            return result.args[0]
    raise ValueError("Unexpected compiler path")


def compile_one(spec, zero):
    """One compiler, its own scratch, log, and process group."""
    with (spec.folder / "build.log").open("xb") as log:
        proc = subprocess.Popen(
            spec.command,
            cwd=spec.folder,
            env=dict(os.environ, TMPDIR=str(spec.folder)),
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        start = perf_counter() - zero
        try:
            status = proc.wait(timeout=TIMEOUT)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        require(status == 0)
    end = perf_counter() - zero
    info = spec.binary.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and info.st_uid == os.getuid()
        and 0 < info.st_size <= 2**29
    )
    return dict(start_s=start, end_s=end, sha256=SR.digest(spec.binary))


class Delivery:
    """Hand the builders a unique completed binary for each matching request."""

    def __init__(self, specs, clocks):
        self.todo = list(zip(specs, clocks, strict=True))

    def run(self, cmd, **kw):
        if cmd[0] != SR.NVCC:
            require(cmd[0] == triangle.out.TOOL)
            return subprocess.run(cmd, **kw)
        folder = kw["cwd"]
        require(self.todo and kw["check"] is True and kw["stdout"] is kw["stderr"])
        spec, clock = self.todo[0]
        dst = folder / spec.binary.name
        require(tuple(cmd) == spec.command and not os.path.lexists(dst))
        require(
            (folder / spec.source).read_bytes()
            == (spec.folder / spec.source).read_bytes()
        )
        require(SR.digest(spec.binary) == clock["sha256"])
        spec.binary.rename(dst)
        kw["stdout"].write((spec.folder / "build.log").read_text())
        self.todo.pop(0)
        return subprocess.CompletedProcess(cmd, 0)

    # The builders still query the real driver tools and inspect all eight files.
    def __getattr__(self, name):
        return getattr(subprocess, name)


def validate(row):
    require(
        type(row) is dict
        and row.keys()
        == {
            "version",
            "crop",
            "cpu_count",
            "ready_s",
            "wave_s",
            "publish_s",
            "load_s",
            "elapsed_s",
            "cpu_s",
            "commands",
            "attention",
            "multiplication",
        }
    )
    for name, v in (("version", 2), ("crop", 768), ("cpu_count", 8)):
        require(type(row[name]) is int and row[name] == v)
    attention.validate(row["attention"], combo.ATTENTION_PINS)
    triangle.validate(row["multiplication"], combo.base.PINS)
    for k in ("ready_s", "wave_s", "publish_s", "load_s", "elapsed_s", "cpu_s"):
        require(type(row[k]) is float and math.isfinite(row[k]) and row[k] > 0)
    require(
        row["elapsed_s"] < 600
        and math.isclose(
            row["elapsed_s"],
            sum(row[k] for k in ("ready_s", "wave_s", "publish_s", "load_s")),
            rel_tol=0,
            abs_tol=1e-8,
        )
    )
    calls = row["commands"]
    require(type(calls) is list and len(calls) == 8)
    for (role, i), r in zip(ORDER, calls, strict=True):
        require(type(r) is dict and r.keys() == {"role", "copy", "start_s", "end_s"})
        require(r["role"] == role and type(r["copy"]) is int and r["copy"] == i)
        a, b = r["start_s"], r["end_s"]
        require(type(a) is type(b) is float and 0 < a < b <= row["wave_s"])
        require(b - a < TIMEOUT + 1)
    require(max(r["start_s"] for r in calls) < min(r["end_s"] for r in calls))
    return row


def cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def verify_imports(root):
    """Run after exec so the builder's temporary module paths cannot persist."""
    import torch

    require(torch.cuda.device_count() == 1)
    torch.cuda.set_device(0)
    triangle._device(torch)
    require(len(attention.load(folder=root / "forward")) == 2)
    require(len(triangle.load(folder=root / "input", expected=combo.base.PINS)) == 2)


def fresh_import(root):
    result = subprocess.run(
        [
            sys.executable,
            "-Bs",
            "-m",
            "scripts.openbind.profiling.tpf_parallel_build",
            "--load",
            str(root),
        ],
        check=True,
        stdout=subprocess.PIPE,
        timeout=90,
    )
    require(result.stdout == b"Verified four fresh imports\n")


def build(root):
    zero = perf_counter()
    import torch

    require(torch.cuda.device_count() == 1 and os.environ["SLURM_CPUS_PER_TASK"] == "8")
    torch.cuda.set_device(0)
    triangle._device(torch)
    torch.empty(1, device="cuda")
    require(
        dict(
            nvcc=triangle._version(SR.NVCC),
            cuobjdump=triangle._version(triangle.out.TOOL),
        )
        == triangle.TOOLS
        == attention.TOOLS
    )
    require(SR is triangle.sr)
    sources = {k: (b, s) for b, _ in BUILDERS for k, s in b._sources().items()}
    specs = [request(root, torch, sources[k][0], k, sources[k][1], i) for k, i in ORDER]
    require(all(specs[i].command == specs[i + 4].command for i in range(4)))
    before = cpu()
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        clocks = list(pool.map(compile_one, specs, [start] * 8))
    end = perf_counter()
    cpu_s = cpu() - before
    receipts = []
    for builder, pins in BUILDERS:
        folder = root / next(iter(pins))
        folder.mkdir(mode=0o700)
        order = [ORDER.index((k, i)) for k in builder.KEYS for i in range(2)]
        compiler = Delivery([specs[j] for j in order], [clocks[j] for j in order])
        with patch.object(builder, "subprocess", compiler):
            receipts.append(builder.build(folder=folder, expected=pins))
        require(not compiler.todo)
        files = json.loads((folder / "build.json").read_bytes())["binary_sha256"]
        require(files == {k: clocks[ORDER.index((k, 0))]["sha256"] for k in pins})
    published = perf_counter()
    fresh_import(root)
    loaded = perf_counter()
    return validate(
        dict(
            version=2,
            crop=768,
            cpu_count=8,
            ready_s=start - zero,
            wave_s=end - start,
            publish_s=published - end,
            load_s=loaded - published,
            elapsed_s=loaded - zero,
            cpu_s=cpu_s,
            attention=receipts[0],
            multiplication=receipts[1],
            commands=[
                dict(role=k, copy=i, start_s=r["start_s"], end_s=r["end_s"])
                for (k, i), r in zip(ORDER, clocks, strict=True)
            ],
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--load":
        root = attention._private(sys.argv[2])
        require(root.parent == Path(os.environ["TMPDIR"]))
        verify_imports(root)
        print("Verified four fresh imports")
    else:
        require(len(sys.argv) == 1)
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            print(json.dumps(build(attention._private(tmp)), allow_nan=False))
