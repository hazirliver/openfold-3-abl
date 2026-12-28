"""Small safety and integrity checks. No test allocates the 736 MiB case."""

import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import check_zip_large as large


class BudgetTest(unittest.TestCase):
    def test_isolated_limits(self):
        self.assertEqual(
            (large.OUTPUT, large.INPUT, large.ARCHIVE),
            tuple(v * large.MIB for v in (768, 64, 1280)),
        )
        self.assertEqual(
            (
                large.cost.OUTPUT_LIMIT,
                large.cost.COMPRESSED_LIMIT,
                large.cost.ARCHIVE_LIMIT,
            ),
            tuple(v * large.MIB for v in (256, 64, 512)),
        )
        self.assertEqual(large.probe.NATIVE_CAP, 64 * large.MIB)

    def test_insufficient_resources_fail_before_children(self):
        for free, disk, limit in (
            (large.HEADROOM - 1, large.SCRATCH, large.ADDRESS),
            (large.HEADROOM, large.SCRATCH - 1, large.ADDRESS),
            (large.HEADROOM, large.SCRATCH, large.ADDRESS - 1),
        ):
            with (
                patch.object(large, "_available", return_value=free),
                patch.object(
                    large.shutil, "disk_usage", return_value=SimpleNamespace(free=disk)
                ),
                patch.object(large.resource, "getrlimit", return_value=(limit, limit)),
                patch.object(large.probe, "_child") as child,
                self.assertRaises(RuntimeError),
            ):
                large.measure(1)
            child.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class LargeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "small.npz"
        self.info = large._fixture(self.path, 1)
        self.lib = large.probe._library()

    def test_matching_output(self):
        self.assertTrue(35 < self.info["expansion"] < 44)
        for lib in (None, self.lib):
            value = large._load(self.path, lib)
            self.assertEqual(value.nbytes, large.MIB)
            self.assertEqual(
                large.probe._digest(dict(arrays=dict(array_0=value))),
                self.info["sha256"],
            )

    def test_headers_and_crc(self):
        raw = self.path.read_bytes()
        extra = large.cost.HEADER.size + len(large.NAME)
        for pos in (18, 22, extra + 4, extra + 12, 14):
            changed = bytearray(raw)
            changed[pos] ^= 1
            if pos == 14:
                changed[raw.rindex(zipfile.stringCentralDir) + 16] ^= 1
            self.path.write_bytes(changed)
            for lib in (None, self.lib):
                with self.assertRaises(zipfile.BadZipFile):
                    large._load(self.path, lib)

    def test_exact_native_lengths(self):
        if not self.lib:
            self.skipTest("Optional libdeflate unavailable")
        with zipfile.ZipFile(self.path) as archive, archive.open(large.NAME) as member:
            info = archive.getinfo(large.NAME)
            start = member._orig_compress_start
        data = self.path.read_bytes()[start : start + info.compress_size]
        for raw, n in (
            (data[:-1], info.file_size),
            (data + b"x", info.file_size),
            (data, info.file_size - 1),
            (data, info.file_size + 1),
        ):
            info.compress_size, info.file_size = len(raw), n
            with self.assertRaises(zipfile.BadZipFile):
                large._native(self.lib, raw, info)

    def test_caps_and_multiple_entries(self):
        for key, n in (("OUTPUT", large.MIB), ("INPUT", 1), ("ARCHIVE", large.MIB)):
            with patch.object(large, key, n), self.assertRaises(zipfile.BadZipFile):
                large._load(self.path, self.lib)
        with zipfile.ZipFile(self.path, "a") as archive:
            archive.writestr("second.npy", b"")
        with self.assertRaises(zipfile.BadZipFile):
            large._load(self.path, None)

    @unittest.skipUnless(sys.platform == "linux", "Linux CPU probe")
    def test_small_abba(self):
        try:
            large._preflight(self.path.parent)
        except RuntimeError as error:
            self.skipTest(str(error))
        row = large.measure(1)
        self.assertEqual(row["sha256"], self.info["sha256"])
        self.assertEqual(row["order"], ("bounded", "native", "native", "bounded"))
        for arm, runs in row["runs"].items():
            self.assertEqual(len(runs), 2)
            self.assertGreater(row["summary"][arm]["payload_mib_per_s"], 0)
            for run in runs:
                self.assertEqual(run["native"], int(arm == "native"))
                self.assertEqual(len(run["wall_ms"]), large.probe.REPEATS)
                self.assertTrue(0 < run["peak_mib"] < row["address_limit_mib"])


if __name__ == "__main__":
    unittest.main()
