"""Exercise the embedded transfer and the adapted restore reader without a GPU."""

import inspect
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from scripts.openbind.profiling import rerun, tpf_tri_prefix, tpf_tri_restore
from scripts.openbind.profiling.test_tpf_tri_restore import load
from scripts.openbind.profiling.tpf_tri_transfer import transfer


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reproduce the real three-file reader, including its pinned validator.
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        for name in ("tpf_build_restore", "tpf_parallel_restore", "tpf_tri_build"):
            shutil.copyfile(rerun.HERE / f"{name}.py", folder / f"{name}.py")
        tpf_tri_restore.adapt(folder, tpf_tri_prefix.pins())
        cls.cold = load(folder / "tpf_build_restore.py")
        source = {}
        exec(inspect.getsource(transfer), source)
        cls.embedded = staticmethod(source["transfer"])

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.storage, self.target = root / "results", root / "local"
        for folder in (self.storage, self.target):
            folder.mkdir(mode=0o700)
        self.end = perf_counter() + 60
        self.inspect = self.enterContext(patch.object(self.cold, "_inspect"))
        self.prepare()

    def prepare(self, a=30, b=48, *, pins=None):
        files = dict(input=b"a" * a, output=b"b" * b)
        builder = self.cold.builder
        receipt = builder._receipt(
            pins or self.cold.PINS, dict(input=0, output=0), True
        )
        manifest = dict(receipt=receipt, binary_sha256=self.cold._digest(files))
        files["manifest"] = builder._canonical(manifest).encode()
        self.files = files
        self.hashes = self.cold._digest(files)

    def execute(self):
        return self.embedded(
            self.cold, self.target, self.files, self.hashes, self.end, self.storage
        )

    def empty(self):
        self.assertFalse(any(self.storage.iterdir()))
        self.assertFalse(any(self.target.iterdir()))

    def test_exact_transfer(self):
        # Same byte counts as job 9769, with synthetic contents.
        self.prepare(2009960, 2198368)
        payload = b"".join(self.files.values())
        sync = os.fsync

        def check(fd):
            info = os.fstat(fd)
            self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)
            self.assertEqual(info.st_nlink, 0)
            self.assertEqual(info.st_size, len(payload))
            self.assertEqual(os.pread(fd, len(payload), 0), payload)
            self.empty()
            sync(fd)

        with patch.object(os, "fsync", side_effect=check) as synced:
            result = self.execute()
        synced.assert_called_once()
        self.inspect.assert_called_once_with(self.target, self.end)
        self.assertFalse(any(self.storage.iterdir()))
        self.assertEqual(self.cold._snapshot(self.target, self.hashes), self.files)
        self.assertEqual(result.keys(), {"write_s", "read_s", "bytes"})
        self.assertEqual(result["bytes"], 4209516)
        for key in ("write_s", "read_s"):
            self.assertIs(type(result[key]), float)
            self.assertGreater(result[key], 0)

    def test_corrupted_readback(self):
        for change in (
            lambda fd: os.ftruncate(fd, 1),
            lambda fd: os.write(fd, b"trailing"),
            lambda fd: os.pwrite(fd, b"x", 1),
        ):
            with (
                self.subTest(change),
                patch.object(os, "fsync", side_effect=change),
                self.assertRaises(ValueError),
            ):
                self.execute()
            self.empty()
        self.inspect.assert_not_called()

    def test_pins_and_rollback(self):
        with (
            patch.dict(self.hashes, input="f" * 64),
            patch.object(tempfile, "TemporaryFile", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            self.execute()
        # Even a self-consistent alternate manifest cannot override 9711.
        self.prepare(pins=dict(self.cold.PINS, input="f" * 64))
        with self.assertRaises(ValueError):
            self.execute()
        self.inspect.assert_not_called()
        self.empty()
        self.prepare()
        self.inspect.side_effect = ValueError("changed CUDA text")
        with self.assertRaisesRegex(ValueError, "changed CUDA text"):
            self.execute()
        self.empty()

    def test_failure_cleanup(self):
        with (
            patch.object(os, "fsync", side_effect=OSError("sync failed")),
            self.assertRaises(OSError),
        ):
            self.execute()
        self.empty()
        with (
            patch.object(tempfile, "TemporaryFile", tempfile.NamedTemporaryFile),
            self.assertRaises(ValueError),
        ):
            self.execute()
        self.empty()
        self.end = perf_counter() - 1
        with self.assertRaises(TimeoutError):
            self.execute()
        self.empty()
        self.inspect.assert_not_called()

    def test_private_paths(self):
        for folder in (self.storage, self.target):
            folder.chmod(0o755)
            with self.assertRaises(ValueError):
                self.execute()
            folder.chmod(0o700)
            self.empty()
        existing = self.target / self.cold.FILES["output"]
        existing.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(existing.read_bytes(), b"keep")
        self.assertEqual(list(self.target.iterdir()), [existing])
        self.inspect.assert_not_called()
