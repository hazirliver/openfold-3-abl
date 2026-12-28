"""Local CPU-only NPZ probe. No caller-supplied archives or model imports.

Use python -B -m scripts.openbind.profiling.test_deflate_probe [--measure].
Only the synthetic object arrays generated here are trusted for unpickling.
Each measured child opens, allocates, verifies CRC, and unpickles on every
iteration. Content hashing is outside the timer. RSS includes the interpreter.
"""

import ast
import ctypes as ct
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import resource
import statistics
import struct
import sys
import tempfile
import time
import unittest
import zipfile
import zlib
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling.test_msa_readinto import patched

MIB = 1 << 20
NATIVE_CAP = 64 * MIB
ARCHIVE_CAP = 128 * MIB
HEADER = struct.Struct("<4s5H3I2H")
REPEATS = 5


def _require(ok):
    if not ok:
        raise zipfile.BadZipFile("Invalid synthetic ZIP member")


@cache
def _bounded():
    # Reuse only the existing reader wrappers, without importing the model.
    names = {"_BoundedMember", "_BoundedArchive"}
    nodes = [
        n
        for n in ast.parse(patched()).body
        if (isinstance(n, ast.ClassDef) and n.name in names)
        or (
            isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_MSA_READ_CHUNK"
        )
    ]
    namespace = {}
    exec(compile(ast.Module(nodes, type_ignores=[]), "<bounded>", "exec"), namespace)
    return namespace["_BoundedArchive"]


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


def _inflate(lib, raw, size, crc):
    import numpy as np

    _require(0 < len(raw) <= NATIVE_CAP and 0 < size <= NATIVE_CAP)
    out = np.empty(size, dtype=np.uint8)
    address = out.ctypes.data
    used, written = ct.c_size_t(), ct.c_size_t()
    ctx = lib.libdeflate_alloc_decompressor()
    if not ctx:
        raise MemoryError("No decompressor")
    try:
        status = lib.libdeflate_deflate_decompress_ex(
            ctx, raw, len(raw), address, size, ct.byref(used), ct.byref(written)
        )
        _require(status == 0 and used.value == len(raw) and written.value == size)
        _require(lib.libdeflate_crc32(0, address, size) == crc)
    finally:
        lib.libdeflate_free_decompressor(ctx)
    return out


class _Buffer(io.RawIOBase):
    """Allow pickle to read into its own arrays without a second BytesIO copy."""

    def __init__(self, array):
        self.view = memoryview(array)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, len(self.view))[whence] + offset
        _require(0 <= pos <= len(self.view))
        self.pos = pos
        return pos

    def readinto(self, dest):
        dest = memoryview(dest).cast("B")
        chunk = self.view[self.pos : self.pos + len(dest)]
        dest[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def _offset(fd, member, info):
    # ZipFile.open has already validated the name, ZIP signature and bounds.
    # Accept plain local headers and NumPy's forced ZIP64 size extension.
    offset = getattr(member, "_orig_compress_start", None)
    end = getattr(info, "_end_offset", None)
    if offset is None or end is None:
        return None
    raw = os.pread(fd, HEADER.size, info.header_offset)
    _require(len(raw) == HEADER.size)
    sig, _, flags, method, _, _, crc, packed, size, n, extra = HEADER.unpack(raw)
    _require(
        sig == b"PK\x03\x04"
        and flags == info.flag_bits
        and method == info.compress_type
        and crc == info.CRC
        and info.header_offset + HEADER.size + n + extra == offset
        and offset + info.compress_size <= end <= ARCHIVE_CAP
    )
    if extra == 20 and packed == size == 0xFFFFFFFF:
        block = os.pread(fd, 20, offset - 20)
        _require(len(block) == 20)
        tag, length, size, packed = struct.unpack("<HHQQ", block)
        _require((tag, length) == (1, 16))
    elif extra:
        return None
    _require((packed, size) == (info.compress_size, info.file_size))
    return offset


class _Archive:
    def __init__(self, archive, fd, lib, cap=NATIVE_CAP):
        members = archive.infolist()
        _require(
            0 < len(members) <= 8 and sum(i.file_size for i in members) <= ARCHIVE_CAP
        )
        _require(all(0 < i.compress_size <= ARCHIVE_CAP for i in members))
        self.bounded = _bounded()(archive)
        self.fd = fd
        self.lib = lib
        self.cap = min(cap, NATIVE_CAP)
        self.native = 0

    def __getattr__(self, name):
        return getattr(self.bounded, name)

    @contextmanager
    def open(self, key):
        info = self.bounded.getinfo(key)
        with self.bounded.open(key) as member:
            offset = None
            if (
                self.lib is not None
                and info.compress_type == zipfile.ZIP_DEFLATED
                and not info.flag_bits
                and info.filename.endswith(".npy")
                and 0 < info.file_size <= self.cap
                and info.compress_size <= self.cap
            ):
                offset = _offset(self.fd, member, info)
            if offset is None:
                yield member
                while member.read(65536):  # Always finish the stdlib CRC check.
                    pass
                return
            raw = os.pread(self.fd, info.compress_size, offset)
            _require(len(raw) == info.compress_size)
            data = _inflate(self.lib, raw, info.file_size, info.CRC)
            del raw
            self.native += 1
            with io.BufferedReader(_Buffer(data)) as stream:
                yield stream


def _parse(path, lib, cap=NATIVE_CAP):
    import numpy as np

    # This helper is used only with _fixture's temporary archives.
    with path.open("rb") as source:
        _require(0 < os.fstat(source.fileno()).st_size <= ARCHIVE_CAP)
        with np.load(source, allow_pickle=True) as archive:
            archive.zip = _Archive(archive.zip, source.fileno(), lib, cap)
            return {k: archive[k].item() for k in archive.files}, archive.zip.native


def _digest(contents):
    digest = hashlib.sha256()
    for key, member in contents.items():
        for name, a in member.items():
            digest.update(repr((key, name, a.shape, a.dtype.str)).encode())
            digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def _fixture(path, rows, density, compressed=True):
    import numpy as np

    rng = np.random.default_rng(42)
    shape = (rows, 768)
    codes = rng.integers(0, 20, shape, dtype=np.uint8)
    codes[rng.integers(0, 100, shape, dtype=np.uint8) >= density] = 20
    data = dict(
        symbols=np.array(list("abcdefghijklmnopqrst."))[codes],
        flags=(rng.integers(0, 1000, shape, dtype=np.uint16) < 11).astype(np.int64),
        labels=np.asarray([f"row{i:013}" for i in range(rows)], dtype="U18"),
    )
    (np.savez_compressed if compressed else np.savez)(path, payload=data)
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()[0]
        return dict(
            compressed=info.compress_size,
            inflated=info.file_size,
            sha256=_digest(dict(payload=data)),
        )


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class DeflateProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.npz"

    def test_content_and_fallback(self):
        for compressed in (False, True):
            receipt = _fixture(self.path, 256, 75, compressed)
            for lib, cap in (
                (None, NATIVE_CAP),
                (_library(), 8),
                (_library(), NATIVE_CAP),
            ):
                result, used = _parse(self.path, lib, cap)
                self.assertEqual(_digest(result), receipt["sha256"])
                self.assertEqual(used, int(compressed and lib is not None and cap > 8))

    def test_crc(self):
        for compressed in (False, True):
            _fixture(self.path, 256, 10, compressed)
            raw = bytearray(self.path.read_bytes())
            # Change only the expected CRC, never any serialized values.
            raw[14] ^= 1
            raw[raw.rindex(zipfile.stringCentralDir) + 16] ^= 1
            self.path.write_bytes(raw)
            for lib in (None, _library()):
                with self.assertRaises(zipfile.BadZipFile):
                    _parse(self.path, lib)

    def test_format_fallback_and_size_guard(self):
        class Sequential(io.BytesIO):
            def seek(self, *args):
                raise io.UnsupportedOperation

        expected = _fixture(self.path, 256, 10)
        with zipfile.ZipFile(self.path) as archive:
            blob = archive.read("payload.npy")
        # Oversized aggregate output must be rejected even on the fallback.
        with patch(f"{__name__}.ARCHIVE_CAP", len(blob) - 1):
            for lib in (None, _library()):
                with self.assertRaises(zipfile.BadZipFile):
                    _parse(self.path, lib)
        # Unknown extras or data descriptors always use the bounded reader.
        for stream, extra in ((io.BytesIO(), b"\xfe\xca\0\0"), (Sequential(), b"")):
            info = zipfile.ZipInfo("payload.npy")
            info.extra = extra
            with zipfile.ZipFile(stream, mode="w") as archive:
                archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
            self.path.write_bytes(stream.getvalue())
            data, native = _parse(self.path, _library())
            self.assertEqual(native, 0)
            self.assertEqual(_digest(data), expected["sha256"])

    def test_exact_stream_bounds(self):
        lib = _library()
        if lib is None:
            self.skipTest("Optional libdeflate unavailable")
        plain = bytes(range(256)) * 43
        obj = zlib.compressobj(wbits=-15)
        raw = obj.compress(plain) + obj.flush()
        size, crc = len(plain), zlib.crc32(plain)
        self.assertEqual(_inflate(lib, raw, size, crc).tobytes(), plain)
        for stream, length in (
            (raw, 0),
            (raw, NATIVE_CAP + 1),
            (raw, size - 1),
            (raw, size + 1),
            (raw[:-1], size),
            (raw + b"extra", size),
        ):
            with self.assertRaises(zipfile.BadZipFile):
                _inflate(lib, stream, length, crc)


def _measure(path, native, expected):
    import numpy as np

    _bounded()
    lib = _library() if native else None
    if native and lib is None:
        raise RuntimeError("Optional libdeflate unavailable")
    wall, cpu = [], []
    for i in range(REPEATS + 1):
        t0 = time.process_time()
        start = time.perf_counter()
        data, used = _parse(path, lib)
        duration = time.perf_counter() - start
        elapsed_cpu = time.process_time() - t0
        if used != int(native) or _digest(data) != expected:
            raise ValueError("Wrong decoder or content")
        if i:
            wall.append(duration * 1e3)
            cpu.append(elapsed_cpu * 1e3)
        del data
    return dict(
        numpy=np.__version__,
        wall_ms=wall,
        cpu_ms=cpu,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def _send(pipe, fn, args):
    pipe.send(fn(*args))


def _child(fn, *args):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    with reader, writer:
        proc = context.Process(target=_send, args=(writer, fn, args))
        proc.start()
        writer.close()
        proc.join()
        if proc.exitcode:
            raise RuntimeError("Synthetic measurement failed")
        return reader.recv()


def measure():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.npz"
        for rows in (1024, 6144):
            for density in (10, 75):
                data = _child(_fixture, path, rows, density)
                runs = {"bounded": [], "deflate": []}
                for arm in ("bounded", "deflate", "deflate", "bounded"):
                    runs[arm].append(
                        _child(_measure, path, arm == "deflate", data["sha256"])
                    )
                result = dict(
                    **data,
                    shape=[rows, 768],
                    density_pct=density,
                    runs=runs,
                    python=sys.version.split()[0],
                    repeats=REPEATS,
                )
                for name, entries in runs.items():
                    result[name] = dict(
                        median_ms=statistics.median(
                            t for r in entries for t in r["wall_ms"]
                        ),
                        median_cpu_ms=statistics.median(
                            t for r in entries for t in r["cpu_ms"]
                        ),
                        peak_mib=max(r["peak_mib"] for r in entries),
                    )
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        measure()
    else:
        unittest.main()
