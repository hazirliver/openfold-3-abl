"""Synthetic Linux CPU stress test of one-member-at-a-time ZIP staging.

Run python -B -m scripts.openbind.profiling.check_zip_staging --measure.
Only local numeric fixtures are used. Timers include opening and loading every
array. Generation and hashing occur outside the timers. No pickle is enabled.
"""

import argparse
import ctypes as ct
import io
import json
import os
import resource
import stat
import statistics
import struct
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from scripts.openbind.profiling import archive_cost as cost
from scripts.openbind.profiling import test_deflate_probe as probe
from scripts.openbind.profiling.test_deflate_probe import MIB, _require

ORDER = ("bounded", "native", "native", "bounded")
LIMIT = 1280 * MIB
DUPLICATE = cost.OTHER_REASONS.index("zip64_duplicate_sizes") + 1


def _fixture(path, count, mib, codec=zipfile.ZIP_DEFLATED):
    import numpy as np

    _require(0 < count <= 8 and 0 < count * mib <= 192)
    rng = np.random.default_rng(42)
    arrays = {}
    with zipfile.ZipFile(path, "w", compression=codec) as archive:
        for i in range(count):
            key = f"array_{i}"
            a = rng.integers(0, 20, (256 * mib, 1024), dtype=np.int32)
            a[rng.integers(0, 100, a.shape, dtype=np.uint8) >= 4] = 20
            arrays[key] = a
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, a, allow_pickle=False)
    # Keep the single 20-byte ZIP64 extension, replacing both sentinel sizes
    # with their matching 32-bit values in the generated local header only.
    with path.open("r+b") as source, zipfile.ZipFile(source) as archive:
        fd = source.fileno()
        disk = os.fstat(fd).st_size
        entries = archive.infolist()
        for info in entries:
            with archive.open(info) as member:
                _require(cost._layout(fd, disk, member, info) == (cost.ZIP64, 0))
            sizes = struct.pack("<II", info.compress_size, info.file_size)
            _require(os.pwrite(fd, sizes, info.header_offset + 18) == len(sizes))
    return dict(
        sha256=probe._digest(dict(arrays=arrays)),
        compressed=sum(i.compress_size for i in entries),
        inflated=sum(i.file_size for i in entries),
        members=count,
        payload_mib=count * mib,
    )


def _inflate(lib, raw, info):
    # The small probe's _inflate applies a symmetric 64 MiB cap. Keep that
    # helper unmodified and use its configured ABI with separate caps here.
    import numpy as np

    size = info.file_size
    _require(
        0 < size <= cost.OUTPUT_LIMIT
        and 0 < len(raw) == info.compress_size <= cost.COMPRESSED_LIMIT
    )
    out = np.empty(size, dtype=np.uint8)
    used, written = ct.c_size_t(), ct.c_size_t()
    ctx = lib.libdeflate_alloc_decompressor()
    if not ctx:
        raise MemoryError("No decompressor")
    try:
        status = lib.libdeflate_deflate_decompress_ex(
            ctx, raw, len(raw), out.ctypes.data, size, ct.byref(used), ct.byref(written)
        )
        _require(status == 0 and used.value == len(raw) and written.value == size)
        _require(lib.libdeflate_crc32(0, out.ctypes.data, size) == info.CRC)
    finally:
        lib.libdeflate_free_decompressor(ctx)
    return out


class _Reader:
    def __init__(self, archive, lib):
        self.fd = archive.fp.fileno()
        st = os.fstat(self.fd)
        entries = archive.infolist()
        names = [i.filename for i in entries]
        total = sum(i.file_size for i in entries)
        _require(
            stat.S_ISREG(st.st_mode)
            and 0 < st.st_size <= cost.ARCHIVE_LIMIT
            and 0 < len(entries) <= cost.MAX_ENTRIES
            and total <= cost.ARCHIVE_LIMIT
            and cost._distinct_arrays(names)
            and all(
                i.filename == i.orig_filename
                and i.filename.removesuffix(".npy").isidentifier()
                and stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG)
                and 0 < i.compress_size <= cost.COMPRESSED_LIMIT
                and 0 < i.file_size <= cost.OUTPUT_LIMIT
                for i in entries
            )
        )
        self.file = dict(
            source_ok=True,
            entries=len(entries),
            disk=st.st_size,
            inflated=total,
            rows=[dict(compressed_bytes=i.compress_size) for i in entries],
        )
        self.lib = lib
        self.bounded = probe._bounded()(archive)
        self.active = False
        self.native = self.duplicates = 0

    def __getattr__(self, name):
        return getattr(self.bounded, name)

    @contextmanager
    def open(self, key):
        info = self.bounded.getinfo(key)
        _require(not self.active and info.header_offset >= 0)
        with self.bounded.open(key) as member:
            layout, reason = cost._layout(self.fd, self.file["disk"], member, info)
            if layout == cost.OTHER and reason != DUPLICATE:
                # A different valid extra field uses stdlib. Inconsistent
                # metadata or a failed header read must never trigger a retry.
                _require(
                    cost.OTHER_REASONS[reason - 1]
                    in {"extra_unknown", "extra_timestamp", "extra_unix", "extra_ntfs"}
                )
            self.duplicates += reason == DUPLICATE
            row = dict(
                layout=layout,
                reason=reason,
                codec=info.compress_type,
                flags=info.flag_bits,
                npy=True,
                compressed_bytes=info.compress_size,
                inflated_bytes=info.file_size,
            )
            if self.lib is None or not cost._eligible(self.file, row):
                yield member
                _require(
                    not member.read(1)
                    and member.tell() == info.file_size
                    and member._compress_left == 0
                    and member._running_crc == info.CRC
                )
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    decoder = member._decompressor
                    _require(
                        decoder.eof
                        and not decoder.unused_data
                        and not decoder.unconsumed_tail
                    )
                elif info.compress_type == zipfile.ZIP_STORED:
                    _require(info.compress_size == info.file_size)
                return
            self.active = True
            try:
                raw = os.pread(self.fd, info.compress_size, member._orig_compress_start)
                buf = probe._Buffer(_inflate(self.lib, raw, info))
                del raw
                self.native += 1
                try:
                    with io.BufferedReader(buf) as stream:
                        yield stream
                        _require(stream.tell() == info.file_size)
                finally:
                    buf.view.release()
            finally:
                self.active = False


def _parse(path, lib):
    import numpy as np

    with path.open("rb") as source:
        _require(0 < os.fstat(source.fileno()).st_size <= cost.ARCHIVE_LIMIT)
        with np.lib.npyio.NpzFile(source, allow_pickle=False) as archive:
            reader = archive.zip = _Reader(archive.zip, lib)
            values = {key: archive[key] for key in archive.files}
            _require(not reader.active)
            return values, reader.native, reader.duplicates


def _time(path, arm, fixture):
    lib = probe._library() if arm == "native" else None
    if arm == "native" and lib is None:
        raise RuntimeError("libdeflate is required for the native timing")
    wall, cpu = [], []
    for i in range(probe.REPEATS + 1):
        t = time.process_time_ns()
        start = time.perf_counter_ns()
        values, native, duplicates = _parse(path, lib)
        elapsed = time.perf_counter_ns() - start
        used = time.process_time_ns() - t
        _require(
            len(values) == duplicates == fixture["members"]
            and native == (duplicates if lib is not None else 0)
            and probe._digest(dict(arrays=values)) == fixture["sha256"]
        )
        del values
        if i:
            wall.append(elapsed / 1e6)
            cpu.append(used / 1e6)
    return dict(
        wall_ms=wall,
        cpu_ms=cpu,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        native=native,
        duplicates=duplicates,
    )


def _limited(fn, args):
    # Invoked in a fresh, sequential spawn child before importing NumPy.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = LIMIT if soft == resource.RLIM_INFINITY else min(soft, LIMIT)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    import numpy as np

    return fn(*args), np.__version__


def _measure(path, count, mib):
    fixture, numpy = probe._child(_limited, _fixture, (path, count, mib))
    runs = {"bounded": [], "native": []}
    for arm in ORDER:
        result, version = probe._child(_limited, _time, (path, arm, fixture))
        _require(numpy == version and result["peak_mib"] < LIMIT / MIB)
        runs[arm].append(result)
    summary = {}
    for arm, rows in runs.items():
        wall = statistics.median(t for r in rows for t in r["wall_ms"])
        summary[arm] = dict(
            median_ms=wall,
            median_cpu_ms=statistics.median(t for r in rows for t in r["cpu_ms"]),
            payload_mib_per_s=fixture["payload_mib"] * 1000 / wall,
            peak_mib=max(r["peak_mib"] for r in rows),
        )
    a, b = summary["bounded"], summary["native"]
    return dict(
        synthetic=True,
        python=sys.version.split()[0],
        numpy=numpy,
        **fixture,
        expansion=fixture["inflated"] / fixture["compressed"],
        order=ORDER,
        warmup_per_child=1,
        address_limit_mib=LIMIT // MIB,
        runs=runs,
        summary=summary,
        speedup=a["median_ms"] / b["median_ms"],
        extra_peak_mib=b["peak_mib"] - a["peak_mib"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", required=True)
    parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for count in (8, 1):
            result = _measure(Path(tmp) / "numeric.npz", count, 192 // count)
            print(json.dumps(result, allow_nan=False), flush=True)
