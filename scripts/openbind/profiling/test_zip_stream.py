"""Numeric-only synthetic streams. No pickle, model imports or training files."""

import importlib.util
import io
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_zip_staging as fixture
from scripts.openbind.profiling import zip_stream as zs


class _Stdlib:
    """Control without the worker's additional readinto slicing."""

    def __init__(self, archive):
        self.archive = archive

    def __getattr__(self, name):
        return getattr(self.archive, name)

    def open(self, *args, **kwargs):
        return self.archive.open(*args, **kwargs)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class StreamTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.npz"
        self.key = "array_0.npy"
        self.bounded = fixture.probe._bounded()
        self.lib = zs._library()
        zs._worker.cache_clear()
        self.addCleanup(zs._worker.cache_clear)

    def _load(self, base, path=None):
        import numpy as np

        with np.load(path or self.path, allow_pickle=False) as arrays:
            arrays.zip = zs.wrap(base)(arrays.zip)
            result = {k: arrays[k] for k in arrays.files}
            return fixture.probe._digest(dict(arrays=result))

    def test_both_readers_and_counters(self):
        case = fixture._fixture(self.path, 2, 1)
        for base in (self.bounded, _Stdlib):
            self.assertEqual(self._load(base), case["sha256"])
        key = "native" if self.lib else "fallback"
        counters = zs.stats()
        self.assertEqual(len(counters), 8)
        self.assertTrue(all(type(v) is int and v >= 0 for v in counters.values()))
        self.assertEqual(counters[key + "_members"], 4)
        self.assertEqual(counters[key + "_input_bytes"], 2 * case["compressed"])
        self.assertEqual(counters[key + "_output_bytes"], 2 * case["inflated"])
        self.assertGreater(counters[key + "_ns"], 0)
        counters.clear()
        self.assertEqual(len(zs.stats()), 8)
        with patch.object(zs.os, "getpid", return_value=os.getpid() + 1):
            self.assertFalse(any(zs.stats().values()))

    def test_caps_unavailable_and_memory(self):
        case = fixture._fixture(self.path, 2, 1)
        for attr, cap in (
            ("COMPRESSED_LIMIT", 1),
            ("OUTPUT_LIMIT", fixture.MIB),
            ("ARCHIVE_LIMIT", 2 * fixture.MIB),
            ("ARCHIVE_LIMIT", 1),
            ("MAX_ENTRIES", 1),
        ):
            with patch.object(zs.cost, attr, cap):
                self.assertEqual(self._load(self.bounded), case["sha256"])
        with patch.object(zs, "_library", return_value=None):
            self.assertEqual(self._load(self.bounded), case["sha256"])
        self.assertEqual(
            self._load(self.bounded, io.BytesIO(self.path.read_bytes())), case["sha256"]
        )
        self.assertEqual(zs.stats()["fallback_members"], 14)
        self.assertEqual(zs.stats()["native_members"], 0)

    def test_mixed_layouts_and_aliased_keys(self):
        fixture._fixture(self.path, 1, 1)
        with zipfile.ZipFile(self.path) as z:
            blob = z.read(self.key)
        with zipfile.ZipFile(self.path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("plain.npy", blob)
            with z.open("sentinel.npy", "w", force_zip64=True) as member:
                member.write(blob)
            z.writestr("stored.npy", blob, compress_type=zipfile.ZIP_STORED)
            extra = zipfile.ZipInfo("extra.npy")
            extra.extra = b"\xfe\xca\0\0"
            z.writestr(extra, blob, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(self.path) as z:
            reader = zs.wrap(self.bounded)(z)
            for info in z.infolist():
                with reader.open(info) as member:
                    self.assertEqual(member.read(17), blob[:17])
                    member.seek(0)
                    result = bytearray(len(blob))
                    self.assertEqual(member.readinto(result), len(blob))
                    self.assertEqual(result, blob)
        with zipfile.ZipFile(self.path, "a", zipfile.ZIP_DEFLATED) as z:
            z.writestr("plain.npy.npy", blob)
        with (
            zipfile.ZipFile(self.path) as z,
            zs.wrap(_Stdlib)(z).open("plain.npy") as member,
        ):
            self.assertEqual(member.read(5), blob[:5])
        self.assertEqual(zs.stats()["native_members"], 2 if self.lib else 0)
        self.assertEqual(zs.stats()["fallback_members"], 3 if self.lib else 5)

    def test_corrupt_headers_and_partial_crc(self):
        fixture._fixture(self.path, 1, 1)
        raw = self.path.read_bytes()
        extra = zs.cost.HEADER.size + len(self.key)
        for pos in (18, 22, extra + 4, extra + 12, 14):
            changed = bytearray(raw)
            changed[pos] ^= 1
            if pos == 14:
                changed[raw.rindex(zipfile.stringCentralDir) + 16] ^= 1
            self.path.write_bytes(changed)
            for lib in (self.lib, None):
                with (
                    self.subTest(pos=pos, native=bool(lib)),
                    patch.object(zs, "_library", return_value=lib),
                    zipfile.ZipFile(self.path) as z,
                    self.assertRaises(zipfile.BadZipFile),
                    zs.wrap(self.bounded)(z).open(self.key) as member,
                ):
                    member.read(1)
        self.assertFalse(any(zs.stats().values()))

    def test_wrong_output_and_short_native_read(self):
        if self.lib is None:
            self.skipTest("Optional libdeflate unavailable")
        case = fixture._fixture(self.path, 1, 1)
        raw = self.path.read_bytes()
        central = raw.rindex(zipfile.stringCentralDir)
        for size in (case["inflated"] - 1, case["inflated"] + 1):
            changed = bytearray(raw)
            struct.pack_into("<I", changed, 22, size)
            struct.pack_into(
                "<Q", changed, zs.cost.HEADER.size + len(self.key) + 4, size
            )
            struct.pack_into("<I", changed, central + 24, size)
            self.path.write_bytes(changed)
            with self.assertRaises(zipfile.BadZipFile):
                self._load(self.bounded)
        self.path.write_bytes(raw)
        pread = os.pread

        def short(fd, n, pos):
            return pread(fd, n - int(n == case["compressed"]), pos)

        with patch.object(os, "pread", short), self.assertRaises(zipfile.BadZipFile):
            self._load(self.bounded)
        self.assertFalse(any(zs.stats().values()))
        self.assertEqual(self._load(self.bounded), case["sha256"])
        self.assertEqual(zs.stats()["native_members"], 1)

    def test_incomplete_or_trailing_stream(self):
        case = fixture._fixture(self.path, 1, 1)
        raw = self.path.read_bytes()
        start = raw.rindex(zipfile.stringCentralDir)
        for adjustment in (-1, 1):
            data = bytearray(raw)
            central = start
            if adjustment > 0:
                data[start:start] = b"x"
                central += 1
                struct.pack_into(
                    "<I", data, data.rindex(zipfile.stringEndArchive) + 16, central
                )
            # The local, ZIP64 and central declarations agree. The underlying
            # stream consumes a different number of bytes.
            size = case["compressed"] + adjustment
            struct.pack_into("<I", data, 18, size)
            struct.pack_into("<Q", data, zs.cost.HEADER.size + len(self.key) + 12, size)
            struct.pack_into("<I", data, central + 20, size)
            self.path.write_bytes(data)
            for lib in (self.lib, None):
                with (
                    self.subTest(adjustment=adjustment, native=bool(lib)),
                    patch.object(zs, "_library", return_value=lib),
                    self.assertRaises(zipfile.BadZipFile),
                ):
                    self._load(self.bounded)
        self.assertFalse(any(zs.stats().values()))

    def test_nested_partial_consumer_and_release(self):
        if self.lib is None:
            self.skipTest("Optional libdeflate unavailable")
        fixture._fixture(self.path, 1, 1)
        with zipfile.ZipFile(self.path) as z:
            reader = zs.wrap(self.bounded)(z)
            with reader.open(self.key) as member:
                view = member.raw.view
                with zs.wrap(_Stdlib)(z).open(self.key) as other:
                    self.assertIsInstance(other, zipfile.ZipExtFile)
                    self.assertEqual(member.read(33), other.read(33))
            with self.assertRaises(ValueError):
                len(view)
            self.assertEqual(zs.stats()["fallback_members"], 1)
            self.assertEqual(zs.stats()["fallback_ns"], 0)
            with (
                self.assertRaisesRegex(RuntimeError, "consumer"),
                reader.open(self.key) as member,
            ):
                view = member.raw.view
                raise RuntimeError("consumer")
            with self.assertRaises(ValueError):
                len(view)
            with reader.open(self.key) as member:
                self.assertIsInstance(member, io.BufferedReader)
        self.assertEqual(zs.stats()["native_members"], 2)


if __name__ == "__main__":
    unittest.main()
