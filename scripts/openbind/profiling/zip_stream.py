"""Optional one-member staging for the CPU replay's bounded NPZ reader.

Only successful member contexts count. Wall time includes the consumer and
excludes archive construction. Overlapping opens use the bounded stream and
add bytes and counts only, so the outer interval is never charged twice.
"""

import ctypes as ct
import io
import os
import stat
import zipfile
from contextlib import contextmanager
from functools import cache, lru_cache
from threading import Lock
from time import perf_counter_ns

if __package__:
    from scripts.openbind.profiling import archive_cost as cost
else:
    import archive_cost as cost


@lru_cache(maxsize=1)
def _worker(pid):
    # A forked worker must not inherit an active staging slot or counters.
    return (
        Lock(),
        Lock(),
        {
            f"{kind}_{field}": 0
            for kind in ("native", "fallback")
            for field in ("members", "input_bytes", "output_bytes", "ns")
        },
    )


def stats():
    """Return a copy of this worker's cumulative counters."""
    _, lock, counts = _worker(os.getpid())
    with lock:
        return counts.copy()


@cache
def _library():
    try:
        lib = ct.CDLL("libdeflate.so.0")
        ptr, size = ct.c_void_p, ct.c_size_t
        lib.libdeflate_alloc_decompressor.argtypes = []
        lib.libdeflate_alloc_decompressor.restype = ptr
        lib.libdeflate_free_decompressor.argtypes = [ptr]
        lib.libdeflate_free_decompressor.restype = None
        lib.libdeflate_deflate_decompress_ex.argtypes = [
            ptr,
            ct.c_char_p,
            size,
            ptr,
            size,
            ct.POINTER(size),
            ct.POINTER(size),
        ]
        lib.libdeflate_deflate_decompress_ex.restype = ct.c_int
        lib.libdeflate_crc32.argtypes = [ct.c_uint32, ptr, size]
        lib.libdeflate_crc32.restype = ct.c_uint32
        return lib
    except (OSError, AttributeError):
        return None


def _check(ok):
    if not ok:
        raise zipfile.BadZipFile("Inconsistent ZIP data in CPU replay")


def _source(archive):
    try:
        fd = archive.fp.fileno()
        st = os.fstat(fd)
    except (AttributeError, OSError, ValueError):
        return None
    entries = archive.infolist()
    if not (
        stat.S_ISREG(st.st_mode)
        and 0 < st.st_size <= cost.ARCHIVE_LIMIT
        and 0 < len(entries) <= cost.MAX_ENTRIES
        and cost._distinct_arrays([i.filename for i in entries])
        and all(
            i.orig_filename == i.filename
            and stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG)
            for i in entries
        )
    ):
        return None
    return fd, dict(
        disk=st.st_size,
        entries=len(entries),
        source_ok=True,
        inflated=sum(i.file_size for i in entries),
        rows=[dict(compressed_bytes=i.compress_size) for i in entries],
    )


def _decoder(source, member, info):
    if source is None:
        return None
    fd, file = source
    _check(info.header_offset >= 0)
    layout, reason = cost._layout(fd, file["disk"], member, info)
    if layout == cost.OTHER:
        # Unknown metadata can stay on the original reader. A recognized
        # mismatch, truncated header or I/O error cannot be retried.
        _check(
            cost.OTHER_REASONS[reason - 1]
            in {
                "member_not_seekable",
                "missing_data_offset",
                "missing_entry_end",
                "missing_both_offsets",
                "extra_unknown",
                "extra_timestamp",
                "extra_unix",
                "extra_ntfs",
                "zip64_plus_extra",
                "zip64_duplicate_sizes",
            }
        )
    row = dict(
        layout=layout,
        reason=reason,
        codec=info.compress_type,
        flags=info.flag_bits,
        npy=info.filename.endswith(".npy"),
        compressed_bytes=info.compress_size,
        inflated_bytes=info.file_size,
    )
    return _library() if cost._eligible(file, row) else None


def _inflate(lib, fd, offset, info):
    import numpy as np

    size, packed = info.file_size, info.compress_size
    _check(0 < size <= cost.OUTPUT_LIMIT and 0 < packed <= cost.COMPRESSED_LIMIT)
    raw = os.pread(fd, packed, offset)
    _check(len(raw) == packed)
    out = np.empty(size, dtype=np.uint8)
    used, written = ct.c_size_t(), ct.c_size_t()
    ctx = lib.libdeflate_alloc_decompressor()
    if not ctx:
        raise MemoryError("No decompressor")
    try:
        status = lib.libdeflate_deflate_decompress_ex(
            ctx, raw, packed, out.ctypes.data, size, ct.byref(used), ct.byref(written)
        )
        _check(status == 0 and used.value == packed and written.value == size)
        _check(lib.libdeflate_crc32(0, out.ctypes.data, size) == info.CRC)
        return out
    finally:
        lib.libdeflate_free_decompressor(ctx)
        del raw, out


class _Buffer(io.RawIOBase):
    """Expose the verified allocation without a second whole-member copy."""

    def __init__(self, array):
        self.view = memoryview(array)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid whence")
        pos = (0, self.pos, len(self.view))[whence] + offset
        self.pos = min(len(self.view), max(0, pos))
        return self.pos

    def readinto(self, dest):
        target = memoryview(dest).cast("B")
        chunk = self.view[self.pos : self.pos + len(target)]
        target[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)

    def close(self):
        self.view.release()
        super().close()


def _finish(member, info):
    # A partial consumer must not skip the original decoder's CRC check.
    while member.read(65536):
        pass
    _check(
        member.tell() == info.file_size
        and getattr(member, "_left", 0) == 0
        and getattr(member, "_running_crc", info.CRC) == info.CRC
    )
    if info.compress_type == zipfile.ZIP_DEFLATED:
        decoder = getattr(member, "_decompressor", None)
        if decoder is not None:
            _check(
                decoder.eof
                and not decoder.unused_data
                and not decoder.unconsumed_tail
                and member._compress_left == 0
            )
    elif info.compress_type == zipfile.ZIP_STORED:
        _check(info.compress_size == info.file_size)


def wrap(base):
    """Construct a drop-in archive subclass for the bounded reader."""

    class Staged(base):
        def __init__(self, archive):
            super().__init__(archive)
            self._source = _source(archive)

        @contextmanager
        def open(self, name, *args, **kwargs):
            info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
            gate, lock, counts = _worker(os.getpid())
            outer = gate.acquire(blocking=False)
            start = perf_counter_ns()
            try:
                # Retain ZipFile.open's name and overlap checks in both arms.
                with super().open(name, *args, **kwargs) as member:
                    source = (
                        self._source if info is self.getinfo(info.filename) else None
                    )
                    lib = _decoder(source, member, info)
                    if outer and lib is not None:
                        kind = "native"
                        data = _inflate(
                            lib, source[0], member._orig_compress_start, info
                        )
                        with _Buffer(data) as raw, io.BufferedReader(raw) as stream:
                            del data
                            yield stream
                    else:
                        kind = "fallback"
                        yield member
                        _finish(member, info)
                with lock:
                    counts[kind + "_members"] += 1
                    counts[kind + "_input_bytes"] += info.compress_size
                    counts[kind + "_output_bytes"] += info.file_size
                    if outer:
                        counts[kind + "_ns"] += perf_counter_ns() - start
            finally:
                if outer:
                    gate.release()

    return Staged
