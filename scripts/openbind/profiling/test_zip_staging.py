"""Small, locally generated ZIP fixtures only. No production files."""

import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_zip_staging as staging


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class StagingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "small.npz"
        self.lib = staging.probe._library()

    def test_sequential_and_stored_fallback(self):
        for codec in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
            fixture = staging._fixture(self.path, 8, 1, codec)
            for lib in (None, self.lib):
                values, native, duplicates = staging._parse(self.path, lib)
                self.assertEqual(duplicates, 8)
                self.assertEqual(
                    native, 8 if lib and codec == zipfile.ZIP_DEFLATED else 0
                )
                self.assertEqual(
                    staging.probe._digest(dict(arrays=values)), fixture["sha256"]
                )

    def test_unknown_extra_falls_back(self):
        fixture = staging._fixture(self.path, 1, 1)
        with zipfile.ZipFile(self.path) as archive:
            blob = archive.read("array_0.npy")
        info = zipfile.ZipInfo("array_0.npy")
        info.extra = b"\xfe\xca\0\0"
        with zipfile.ZipFile(self.path, "w") as archive:
            archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
        values, native, duplicate = staging._parse(self.path, self.lib)
        self.assertEqual((native, duplicate), (0, 0))
        self.assertEqual(staging.probe._digest(dict(arrays=values)), fixture["sha256"])

    def test_active_and_released(self):
        if self.lib is None:
            self.skipTest("Optional libdeflate unavailable")
        staging._fixture(self.path, 2, 1)
        with zipfile.ZipFile(self.path) as archive:
            reader = staging._Reader(archive, self.lib)
            with reader.open("array_0.npy") as stream:
                view = stream.raw.view
                with (
                    self.assertRaises(zipfile.BadZipFile),
                    reader.open("array_1.npy"),
                ):
                    self.fail("Allowed two simultaneous staging buffers")
                stream.read()
            self.assertFalse(reader.active)
            with self.assertRaises(ValueError):
                len(view)
            with (
                self.assertRaisesRegex(RuntimeError, "stop"),
                reader.open("array_1.npy"),
            ):
                raise RuntimeError("stop")
            self.assertFalse(reader.active)

    def test_bad_sizes_and_crc(self):
        staging._fixture(self.path, 1, 1)
        raw = self.path.read_bytes()
        extra = staging.cost.HEADER.size + len("array_0.npy")
        for pos in (18, 22, extra + 4, extra + 12, 14):
            modified = bytearray(raw)
            modified[pos] ^= 1
            if pos == 14:
                # Keep CRC fields consistent while making their value wrong.
                modified[raw.rindex(zipfile.stringCentralDir) + 16] ^= 1
            self.path.write_bytes(modified)
            for lib in (None, self.lib):
                with (
                    self.subTest(pos=pos, native=bool(lib)),
                    self.assertRaises(zipfile.BadZipFile),
                ):
                    staging._parse(self.path, lib)

    def test_exact_native_stream(self):
        if self.lib is None:
            self.skipTest("Optional libdeflate unavailable")
        staging._fixture(self.path, 1, 1)
        with zipfile.ZipFile(self.path) as archive:
            (info,) = archive.infolist()
            with archive.open(info) as member:
                offset = member._orig_compress_start
        raw = self.path.read_bytes()[offset : offset + info.compress_size]
        for bad in (raw[:-1], raw + b"x"):
            info.compress_size = len(bad)
            with self.assertRaises(zipfile.BadZipFile):
                staging._inflate(self.lib, bad, info)

    def test_caps_and_duplicate_name(self):
        staging._fixture(self.path, 2, 1)
        for name, value in (
            ("COMPRESSED_LIMIT", 1),
            ("OUTPUT_LIMIT", staging.MIB),
            ("ARCHIVE_LIMIT", 2 * staging.MIB),
            ("ARCHIVE_LIMIT", 1),
            ("MAX_ENTRIES", 1),
        ):
            with (
                patch.object(staging.cost, name, value),
                self.assertRaises(zipfile.BadZipFile),
            ):
                staging._parse(self.path, None)
        with zipfile.ZipFile(self.path) as archive:
            a, b = archive.infolist()
            b.orig_filename = b.filename = a.filename
            with self.assertRaises(zipfile.BadZipFile):
                staging._Reader(archive, self.lib)

    @unittest.skipUnless(sys.platform == "linux", "Linux RSS units and RLIMIT_AS")
    def test_small_fresh_process_measurement(self):
        if self.lib is None:
            self.skipTest("Optional libdeflate unavailable")
        result = staging._measure(self.path, 1, 1)
        self.assertEqual(result["order"], ("bounded", "native", "native", "bounded"))
        self.assertGreater(result["speedup"], 0)
        for key, rows in result["runs"].items():
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["duplicates"], 1)
                self.assertEqual(row["native"], int(key == "native"))
                self.assertEqual(len(row["cpu_ms"]), staging.probe.REPEATS)
                self.assertEqual(len(row["wall_ms"]), staging.probe.REPEATS)
                self.assertTrue(0 < row["peak_mib"] < 1280)


if __name__ == "__main__":
    unittest.main()
