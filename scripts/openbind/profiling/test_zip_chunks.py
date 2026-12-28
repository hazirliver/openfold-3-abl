"""Local CPU tests for the synthetic compressed-read sweep."""

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_zip_chunks as chunks


class OrderTest(unittest.TestCase):
    def test_balanced(self):
        orders = list(chunks.orders())
        self.assertEqual(len(orders), 10)
        for i in range(0, len(orders), 2):
            self.assertEqual(orders[i], orders[i + 1][::-1])
        for column in zip(*orders, strict=True):
            self.assertCountEqual(column, chunks.CAPS_KIB * 2)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class RequestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.npz"
        self.expected = chunks.fixture(self.path, 512, 19)

    def test_bytes_and_parity(self):
        with zipfile.ZipFile(self.path) as archive:
            (info,) = archive.infolist()
        base = chunks.verify(self.path, 0, self.expected)
        self.assertGreater(base["max_read"], 65536)
        for kib in chunks.CAPS_KIB:
            with self.subTest(kib=kib):
                row = chunks.verify(self.path, kib, self.expected)
                self.assertEqual(row["compressed"], info.compress_size)
                self.assertEqual(row["inflated"], info.file_size)
                self.assertEqual(row["max_readinto"], chunks.MIB)
                if kib:
                    self.assertLessEqual(row["max_read"], kib * 1024)
                if kib == 32:
                    self.assertGreater(row["reads"], base["reads"])
                actual = chunks.parse(self.path, kib)
                self.assertEqual(chunks._digest(actual), self.expected)

    def test_crc_all_arms(self):
        raw = bytearray(self.path.read_bytes())
        # Change both CRC fields in the generated archive, leaving pickle intact.
        raw[14] ^= 1
        raw[raw.rindex(zipfile.stringCentralDir) + 16] ^= 1
        self.path.write_bytes(raw)
        for kib in chunks.CAPS_KIB:
            with (
                self.subTest(kib=kib),
                self.assertRaisesRegex(zipfile.BadZipFile, "CRC"),
            ):
                chunks.parse(self.path, kib)

    def test_caps_and_wrong_digest(self):
        for attr in ("ARCHIVE_CAP", "NATIVE_CAP"):
            with patch.object(chunks, attr, 1), self.assertRaises(zipfile.BadZipFile):
                chunks.parse(self.path, 64)
        with self.assertRaises(zipfile.BadZipFile):
            chunks.parse(self.path, 1)
        with self.assertRaises(zipfile.BadZipFile):
            chunks.verify(self.path, 64, "wrong")
        with self.assertRaises(zipfile.BadZipFile):
            chunks.fixture(self.path, 8192, 19)

    def test_measure(self):
        result = chunks.measure(self.path, 128, 15)
        self.assertTrue(result["synthetic"])
        self.assertTrue(30 < result["expansion"] < 40)
        for arm in result["arms_kib"].values():
            self.assertEqual(len(arm["wall_ms"]), 10)
            self.assertEqual(len(arm["cpu_ms"]), 10)
            self.assertGreater(arm["paired_speedup"], 0)
        self.assertEqual(result["arms_kib"][0]["paired_speedup"], 1)


if __name__ == "__main__":
    unittest.main()
