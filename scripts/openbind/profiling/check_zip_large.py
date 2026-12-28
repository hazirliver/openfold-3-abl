"""Isolated Linux CPU replay of one large, synthetic numeric ZIP member.

Run python -B -m scripts.openbind.profiling.check_zip_large --measure.
No input paths, pickle, work queues or production limit changes. Timed opens
include full numeric output handling. Content verification is untimed.
"""

import argparse
import ctypes as ct
import io
import json
import os
import resource
import shutil
import statistics
import struct
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from scripts.openbind.profiling import archive_cost as cost
from scripts.openbind.profiling import test_deflate_probe as probe
from scripts.openbind.profiling.test_deflate_probe import MIB, _require

PAYLOAD_MIB = 736
OUTPUT = 768 * MIB
INPUT = 64 * MIB
ARCHIVE = 1280 * MIB
ADDRESS = 2560 * MIB
HEADROOM = 6144 * MIB
SCRATCH = 2048 * MIB
NAME = "array_0.npy"
ORDER = ("bounded", "native", "native", "bounded")
DUPLICATE = cost.OTHER_REASONS.index("zip64_duplicate_sizes") + 1


def _available():
    """Conservatively include cgroup v2 limits at each ancestor."""
    rows = Path("/proc/meminfo").read_text().splitlines()
    available = (
        int(next(r for r in rows if r.startswith("MemAvailable:")).split()[1]) * 1024
    )
    groups = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next(r[4:] for r in groups if r.startswith("0::/"))
    root = Path("/sys/fs/cgroup")
    group = root / relative
    if (
        not group.is_dir()
        or ".." in group.parts
        or not (root / "cgroup.controllers").is_file()
    ):
        raise RuntimeError("Unable to establish Linux memory limits")
    while True:
        if (group / "memory.current").is_file():
            used = int((group / "memory.current").read_text())
            for key in ("memory.max", "memory.high"):
                cap = (group / key).read_text().strip()
                if cap != "max":
                    available = min(available, int(cap) - used)
        if group == root:
            break
        group = group.parent
    return available


def _preflight(folder):
    if sys.platform != "linux" or _available() < HEADROOM:
        raise RuntimeError("Requires Linux with at least 6 GiB available memory")
    if shutil.disk_usage(folder).free < SCRATCH:
        raise RuntimeError("Requires 2 GiB free temporary space")
    for target, required in (
        (resource.RLIMIT_AS, ADDRESS),
        (resource.RLIMIT_DATA, ADDRESS),
        (resource.RLIMIT_FSIZE, ARCHIVE),
    ):
        soft, _ = resource.getrlimit(target)
        if soft != resource.RLIM_INFINITY and soft < required:
            raise RuntimeError("Insufficient process resource limits")
    if probe._library() is None:
        raise RuntimeError("Requires libdeflate")


def _fixture(path, mib):
    import numpy as np

    _require(type(mib) is int and 0 < mib <= PAYLOAD_MIB)
    rng = np.random.default_rng(42)
    array = np.empty((256 * mib, 1024), dtype=np.int32)
    # Windowed generation keeps scratch small. 3.5% varying values give a
    # similar expansion to the largest size bucket in the archive audit.
    for i in range(0, len(array), 512):
        part = array[i : i + 512]
        part[:] = rng.integers(0, 20, part.shape, dtype=np.int32)
        part[rng.integers(0, 1000, part.shape, dtype=np.uint16) >= 35] = 20
    with (
        zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as archive,
        archive.open(NAME, "w", force_zip64=True) as stream,
    ):
        np.lib.format.write_array(stream, array, allow_pickle=False)
    with path.open("r+b") as source, zipfile.ZipFile(source) as archive:
        fd = source.fileno()
        disk = os.fstat(fd).st_size
        info = archive.getinfo(NAME)
        _bounds(info, disk)
        with archive.open(info) as member:
            _require(cost._layout(fd, disk, member, info) == (cost.ZIP64, 0))
        sizes = struct.pack("<II", info.compress_size, info.file_size)
        _require(os.pwrite(fd, sizes, info.header_offset + 18) == len(sizes))
    return dict(
        members=1,
        payload_mib=mib,
        compressed=info.compress_size,
        inflated=info.file_size,
        expansion=info.file_size / info.compress_size,
        sha256=probe._digest(dict(arrays=dict(array_0=array))),
    )


def _bounds(info, disk):
    _require(
        info.orig_filename == info.filename == NAME
        and info.compress_type == zipfile.ZIP_DEFLATED
        and info.flag_bits == 0
        and 0 < info.compress_size <= INPUT
        and 0 < info.file_size <= OUTPUT
        and max(disk, info.file_size) <= ARCHIVE
        and disk > 0
    )


def _native(lib, raw, info):
    """Use the probe's ctypes ABI with this script's independent budget."""
    import numpy as np

    n = info.file_size
    _require(0 < len(raw) == info.compress_size <= INPUT and 0 < n <= OUTPUT)
    data = np.empty(n, dtype=np.uint8)
    used, written = ct.c_size_t(), ct.c_size_t()
    ctx = lib.libdeflate_alloc_decompressor()
    if not ctx:
        raise MemoryError("No decompressor")
    try:
        rc = lib.libdeflate_deflate_decompress_ex(
            ctx, raw, len(raw), data.ctypes.data, n, ct.byref(used), ct.byref(written)
        )
        _require(rc == 0 and used.value == len(raw) and written.value == n)
        _require(lib.libdeflate_crc32(0, data.ctypes.data, n) == info.CRC)
    finally:
        lib.libdeflate_free_decompressor(ctx)
    return data


def _load(path, lib):
    import numpy as np

    with path.open("rb") as source:
        fd = source.fileno()
        disk = os.fstat(fd).st_size
        _require(0 < disk <= ARCHIVE)
        with zipfile.ZipFile(source) as archive:
            _require(archive.namelist() == [NAME])
            info = archive.getinfo(NAME)
            _bounds(info, disk)
            with probe._bounded()(archive).open(NAME) as member:
                _require(
                    cost._layout(fd, disk, member, info) == (cost.OTHER, DUPLICATE)
                )
                if lib is None:
                    array = np.lib.format.read_array(member, allow_pickle=False)
                    _require(
                        member.tell() == info.file_size
                        and not member.read(1)
                        and member._compress_left == 0
                        and member._running_crc == info.CRC
                        and member._decompressor.eof
                        and not member._decompressor.unused_data
                        and not member._decompressor.unconsumed_tail
                    )
                else:
                    packed = os.pread(
                        fd, info.compress_size, member._orig_compress_start
                    )
                    buf = probe._Buffer(_native(lib, packed, info))
                    del packed
                    try:
                        with io.BufferedReader(buf) as stream:
                            array = np.lib.format.read_array(stream, allow_pickle=False)
                            _require(stream.tell() == info.file_size)
                    finally:
                        buf.view.release()
    return array


def _timed(path, arm, fixture):
    _require(arm in ORDER)
    lib = probe._library() if arm == "native" else None
    _require((lib is not None) == (arm == "native"))
    wall, cpu = [], []
    for i in range(1 + probe.REPEATS):
        c = time.process_time_ns()
        t = time.perf_counter_ns()
        arr = _load(path, lib)
        elapsed = time.perf_counter_ns() - t
        used = time.process_time_ns() - c
        _require(
            arr.nbytes == fixture["payload_mib"] * MIB
            and probe._digest(dict(arrays=dict(array_0=arr))) == fixture["sha256"]
        )
        del arr
        if i:
            wall.append(elapsed / 1e6)
            cpu.append(used / 1e6)
    return dict(wall_ms=wall, cpu_ms=cpu, native=int(lib is not None), duplicates=1)


def _limited(fn, args):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS, ADDRESS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (ARCHIVE, ARCHIVE))
    import numpy as np

    result = fn(*args)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    _require(0 < peak < ADDRESS / MIB)
    return result, np.__version__, peak


def measure(mib=PAYLOAD_MIB):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "large.npz"
        _preflight(tmp)
        case, numpy, generation = probe._child(_limited, _fixture, (path, mib))
        runs = {"bounded": [], "native": []}
        for arm in ORDER:
            _preflight(tmp)
            row, version, peak = probe._child(_limited, _timed, (path, arm, case))
            _require(version == numpy)
            runs[arm].append(dict(**row, peak_mib=peak))
    summary = {}
    for arm, rows in runs.items():
        wall = statistics.median(t for r in rows for t in r["wall_ms"])
        summary[arm] = dict(
            median_ms=wall,
            median_cpu_ms=statistics.median(t for r in rows for t in r["cpu_ms"]),
            payload_mib_per_s=mib * 1000 / wall,
            peak_mib=max(r["peak_mib"] for r in rows),
        )
    a, b = summary["bounded"], summary["native"]
    return dict(
        synthetic=True,
        python=sys.version.split()[0],
        numpy=numpy,
        **case,
        order=ORDER,
        warmup_per_child=1,
        fixture_peak_mib=generation,
        address_limit_mib=ADDRESS // MIB,
        output_limit_mib=OUTPUT // MIB,
        input_limit_mib=INPUT // MIB,
        archive_limit_mib=ARCHIVE // MIB,
        runs=runs,
        summary=summary,
        speedup=a["median_ms"] / b["median_ms"],
        extra_peak_mib=b["peak_mib"] - a["peak_mib"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(measure(), allow_nan=False))
