"""CPU-only tests of the private same-decoder ZIP overlap snapshot."""

import ctypes
import hashlib
import os
import subprocess
import sys
import threading
import unittest
import zipfile
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import test_zip_overlap_worker as fixture
from scripts.openbind.profiling import zip16_service_worker as service


class Prepare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(TemporaryDirectory())).resolve()
        command = Path(service.__file__).with_name("lead_cpu.sh")
        subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; lead_cpu_stage "$2" --overlap',
                "_",
                command,
                root,
            ],
            check=True,
            capture_output=True,
        )
        cls.root = root
        cls.sources = {k: (root / k).read_bytes() for k in service.PINS}
        cls.before = {p: p.read_bytes() for p in root.iterdir() if p.is_file()}
        service.adapt(root)

    def test_exact_edits(self):
        expected = {
            p: hashlib.sha256(data).hexdigest() for p, data in self.before.items()
        }
        expected.update({self.root / k: v for k, v in service.STAGED.items()})
        self.assertEqual(
            {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.before},
            expected,
        )
        with self.assertRaises(ValueError):
            service.adapt(self.root)
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import zip_overlap_worker as w; "
                "assert w.zip_overlap.zs is w.zip_stream; "
                "assert w.zip_stream.stats() == w.zip_replay.ZERO",
            ],
            cwd=self.root,
            check=True,
        )

    def test_tamper_fails_before_writes(self):
        for name in service.PINS:
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for k, data in self.sources.items():
                    (root / k).write_bytes(data)
                p = root / name
                p.write_bytes(p.read_bytes() + b"\n")
                before = {p: p.read_bytes() for p in root.iterdir()}
                with self.assertRaises(ValueError):
                    service.adapt(root)
                self.assertEqual(before, {p: p.read_bytes() for p in root.iterdir()})
                p.unlink()
                p.symlink_to(self.root / name)
                with self.assertRaises(ValueError):
                    service.adapt(root)

    def load_worker(self):
        if not find_spec("numpy"):
            self.skipTest("NumPy required")
        import numpy as np

        from scripts.openbind.profiling.test_deflate_probe import _bounded

        self.np = np
        self.base = _bounded()
        self.path = Path(self.enterContext(TemporaryDirectory())) / "arrays.npz"
        self.a = np.arange(530000, dtype=np.int32)
        np.savez_compressed(self.path, a=self.a, b=self.a[:64])
        self.native = self.enterContext(
            patch.object(ctypes, "CDLL", side_effect=OSError)
        )
        with (
            patch.dict(sys.modules),
            patch.object(sys, "path", [str(self.root), *sys.path]),
        ):
            for name in (
                "archive_cost",
                "zip_replay",
                "zip_stream",
                "zip_overlap",
                "zip_overlap_worker",
            ):
                sys.modules.pop(name, None)
            self.worker = import_module("zip_overlap_worker")
        self.zs = self.worker.zip_stream
        self.overlap = self.worker.zip_overlap.Overlap
        self.assertFalse(hasattr(self.zs, "_library") or hasattr(self.zs, "_inflate"))
        self.addCleanup(self.native.assert_not_called)

    def read(self, ctx=None):
        cls = self.zs.wrap(self.base) if ctx is None else ctx.wrap(self.base, wide=True)
        with self.np.load(self.path, allow_pickle=False) as f:
            f.zip = cls(f.zip)
            self.np.testing.assert_array_equal(f["a"], self.a)
            self.np.testing.assert_array_equal(f["b"], self.a[:64])

    def test_ordered_bounded_reads_and_miss(self):
        self.load_worker()
        self.read()
        self.assertEqual(self.zs.stats()["fallback_members"], 2)
        with zipfile.ZipFile(self.path) as z:
            info = z.infolist()[0]
            budget = info.compress_size + info.file_size
        calls = []
        readinto = zipfile.ZipExtFile.readinto

        def counted(member, target):
            if threading.current_thread() is not threading.main_thread():
                calls.append(len(target))
            return readinto(member, target)

        with (
            patch.object(zipfile.ZipExtFile, "readinto", counted),
            patch.object(self.zs, "_finish", wraps=self.zs._finish) as finish,
            self.overlap([self.path], budget) as ctx,
        ):
            self.read(ctx)
        self.assertEqual(max(calls), 1 << 20)
        self.assertEqual(sum(calls), info.file_size)
        self.assertEqual(finish.call_count, 2)
        self.assertEqual(self.zs.stats()["fallback_members"], 3)
        c = ctx.stats()
        self.assertEqual((c["hits"], c["fallback"], c["over_budget"]), (1, 1, 1))
        self.assertEqual(c["input_bytes"] + c["output_bytes"], budget)
        self.assertEqual(c["errors"], 0)
        self.assertFalse(ctx._thread.is_alive())
        self.assertTrue(ctx._queue.empty())

    def test_ineligible_stale_and_cancel(self):
        self.load_worker()
        with self.overlap([self.path]) as ctx:
            ctx._thread.join(5)
            self.assertEqual(ctx.stats()["staged"], 2)
            os.utime(self.path, ns=(100, 100))
            self.read(ctx)
            self.assertEqual(ctx.stats()["fallback"], 2)
            self.assertTrue(ctx._queue.empty())
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            self.overlap([self.path]) as ctx,
            zipfile.ZipFile(self.path) as z,
            ctx.wrap(self.base, wide=True)(z).open("a.npy") as f,
        ):
            self.assertEqual(f.read(6), b"\x93NUMPY")
            raise RuntimeError("abort")
        self.assertTrue(ctx._queue.empty())
        self.assertFalse(ctx._thread.is_alive())
        self.np.savez(self.path, a=self.a, b=self.a[:64])
        with self.overlap([self.path]) as ctx:
            self.read(ctx)
        self.assertEqual((ctx.stats()["staged"], ctx.stats()["fallback"]), (0, 2))

    def test_crc_fatal_even_for_partial_foreground_read(self):
        self.load_worker()
        data = bytearray(self.path.read_bytes())
        data[14] ^= 1
        data[data.index(zipfile.stringCentralDir) + 16] ^= 1
        self.path.write_bytes(data)
        with (
            self.overlap([self.path]) as ctx,
            self.assertRaises(zipfile.BadZipFile),
            zipfile.ZipFile(self.path) as z,
            ctx.wrap(self.base, wide=True)(z).open("a.npy") as f,
        ):
            f.read(1)
        self.assertEqual((ctx.stats()["errors"], ctx.stats()["hits"]), (1, 0))
        self.assertFalse(any(self.zs.stats().values()))

    def test_premature_eof_never_exposes_partial_buffer(self):
        self.load_worker()
        readinto = zipfile.ZipExtFile.readinto

        def short(member, target):
            if threading.current_thread() is threading.main_thread():
                return readinto(member, target)
            return 0 if member.tell() else readinto(member, target[:32])

        with (
            patch.object(zipfile.ZipExtFile, "readinto", short),
            self.overlap([self.path]) as ctx,
        ):
            self.read(ctx)
        c = ctx.stats()
        self.assertEqual((c["errors"], c["staged"], c["fallback"]), (1, 0, 2))
        self.assertGreater(c["output_bytes"], 0)
        self.assertEqual(self.zs.stats()["fallback_members"], 2)

    def test_staged_worker_counters(self):
        self.load_worker()
        case = fixture.Fixture()
        self.addCleanup(case.doCleanups)
        with patch.object(fixture, "worker", self.worker):
            case.setUp()
            rows = {s: case.run_worker(s, n=20) for s in self.worker.SIDES}
        for side, row in rows.items():
            self.worker._verify(row, side, 20)
            self.assertEqual(row["members"], 40)
            self.assertFalse(any(v for k, v in row.items() if k.startswith("native_")))
        self.assertEqual(rows["baseline"]["fallback_members"], 40)
        self.assertEqual(rows["candidate"]["overlap_hits"], 40)
        self.assertEqual(rows["candidate"]["fallback_members"], 0)
        # Full traffic matches. Foreground-only fallback volume intentionally differs.
        for k in ("input_bytes", "output_bytes"):
            self.assertEqual(rows["baseline"][k], rows["candidate"][k])


if __name__ == "__main__":
    unittest.main()
