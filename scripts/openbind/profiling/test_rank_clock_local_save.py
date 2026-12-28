"""Offline checks for atomic, no-replace publication in a fresh replay."""

import errno
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_local_save as save


class LocalSaveTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.directory = self.root / "checkpoints"
        self.directory.mkdir(mode=0o700)
        self.target = self.directory / "epoch=1-step=10.ckpt"
        self.last = self.directory / "last.ckpt"
        self.data = io.BytesIO(b"\x00archive\xff" * 32).getvalue()

    def publish(self):
        return save.publish(self.directory, self.target, self.data)

    def test_short_writes_and_sync_order(self):
        calls = []
        write, fsync, close, link = os.write, os.fsync, os.close, os.link

        def short(fd, buf):
            self.assertIsInstance(buf, memoryview)
            self.assertIs(buf.obj, self.data)
            self.assertFalse(self.target.exists())
            calls.append("write")
            return write(fd, buf[:17])

        def sync(fd):
            calls.append("dir_sync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "sync")
            return fsync(fd)

        def closing(fd):
            if stat.S_ISREG(os.fstat(fd).st_mode):
                calls.append("close")
            close(fd)

        def publish(*args, **kwargs):
            self.assertEqual(calls[-2:], ["sync", "close"])
            calls.append("link")
            link(*args, **kwargs)
            self.assertEqual(self.target.read_bytes(), self.data)

        with (
            patch.object(os, "write", short),
            patch.object(os, "fsync", sync),
            patch.object(os, "close", closing),
            patch.object(os, "link", publish),
        ):
            row = save.publish(self.directory, self.target.name, self.data)
        self.assertIs(save.validate(row), row)
        self.assertEqual(row["bytes"], len(self.data))
        self.assertEqual(row["write_calls"], (len(self.data) + 16) // 17)
        self.assertEqual(row["dir_synced"], 1)
        self.assertEqual(calls[-5:], ["sync", "close", "link", "close", "dir_sync"])
        self.assertEqual(list(self.directory.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)
        self.assertEqual(self.target.stat().st_nlink, 1)

    def test_bad_receipt(self):
        row = self.publish()
        for field in row:
            with self.subTest(field=field), self.assertRaises(ValueError):
                save.validate({k: v for k, v in row.items() if k != field})
        for bad in (
            dict(version=True),
            dict(version=2),
            dict(bytes=0),
            dict(bytes=2**63),
            dict(write_calls=0),
            dict(write_calls=len(self.data) + 1),
            dict(dir_synced=2),
            dict(dir_synced=False),
            dict(total_ns=row["total_ns"] + 1),
            dict(verify_ns=-1),
            dict(link_ns=1.0),
            dict(private="path"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                save.validate(row | bad)

    def test_names_and_data(self):
        for dest in (
            self.root / self.target.name,
            "other/a.ckpt",
            "a/../b.ckpt",
            "../epoch.ckpt",
            "./a.ckpt",
            "",
            ".",
            ".partial.ckpt",
            "last.ckpt",
            "a b.ckpt",
            "unsafe\n.ckpt",
            "x.pt",
            "x..y.ckpt",
        ):
            with self.subTest(dest=dest), self.assertRaises(ValueError):
                save.publish(self.directory, dest, self.data)
        for data in (b"", bytearray(self.data), memoryview(self.data), "not bytes"):
            with self.assertRaises(ValueError):
                save.publish(self.directory, self.target, data)
        self.assertFalse(list(self.directory.iterdir()))

    def test_directory_and_parent_links(self):
        self.directory.chmod(0o750)
        with self.assertRaises(ValueError):
            self.publish()
        self.directory.chmod(0o700)
        with (
            patch.object(os, "geteuid", return_value=-1),
            self.assertRaises(ValueError),
        ):
            self.publish()
        direct = self.root / "link"
        direct.symlink_to(self.directory)
        parent = self.root / "parent"
        parent.symlink_to(self.root)
        for alias in (direct, parent / self.directory.name, Path(".")):
            with self.assertRaises((ValueError, OSError)):
                save.publish(alias, self.target.name, self.data)
        self.assertFalse(list(self.directory.iterdir()))

    def test_existing_or_dangling_name(self):
        for target in (self.target, self.last):
            target.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                self.publish()
            self.assertEqual(target.read_bytes(), b"old")
            target.unlink()
            target.symlink_to("missing")
            with self.assertRaises(FileExistsError):
                self.publish()
            self.assertEqual(os.readlink(target), "missing")
            target.unlink()
        self.assertFalse(list(self.directory.iterdir()))

    def test_competing_publisher_wins(self):
        link = os.link
        for symlink in (False, True):

            def compete(*args, symlink=symlink, **kwargs):
                if symlink:
                    self.target.symlink_to("missing")
                else:
                    self.target.write_bytes(b"other")
                link(*args, **kwargs)

            with patch.object(os, "link", compete), self.assertRaises(FileExistsError):
                self.publish()
            self.assertEqual(list(self.directory.iterdir()), [self.target])
            if symlink:
                self.assertEqual(os.readlink(self.target), "missing")
            else:
                self.assertEqual(self.target.read_bytes(), b"other")
            self.target.unlink()

    def test_temporary_replaced_before_link(self):
        previous = self.root / "previous.ckpt"
        previous.write_bytes(b"old")
        link = os.link

        def swap(*args, **kwargs):
            (temp,) = self.directory.iterdir()
            temp.unlink()
            temp.symlink_to(previous)
            link(*args, **kwargs)

        with patch.object(os, "link", swap), self.assertRaises((OSError, ValueError)):
            self.publish()
        self.assertEqual(previous.read_bytes(), b"old")
        self.assertFalse(os.path.lexists(self.target))
        (remaining,) = self.directory.iterdir()
        self.assertTrue(remaining.is_symlink())

    def test_interruption_or_io_error_before_link(self):
        for method, failure in (
            ("write", KeyboardInterrupt()),
            ("write", OSError(errno.ENOSPC, "full")),
            ("fsync", OSError(errno.EINVAL, "unsupported file sync")),
            ("link", OSError(errno.EXDEV, "wrong device")),
        ):
            with (
                self.subTest(method=method),
                patch.object(os, method, side_effect=failure),
                self.assertRaises(type(failure)),
            ):
                self.publish()
            self.assertFalse(list(self.directory.iterdir()))
        for short in (0, len(self.data), len(self.data) + 1):
            with (
                patch.object(os, "write", return_value=short),
                self.assertRaises(ValueError),
            ):
                self.publish()
            self.assertFalse(list(self.directory.iterdir()))

    def test_close_error(self):
        close = os.close

        def fail(fd):
            regular = stat.S_ISREG(os.fstat(fd).st_mode)
            close(fd)
            if regular:
                raise OSError(errno.EIO, "close failed")

        with patch.object(os, "close", fail), self.assertRaises(OSError):
            self.publish()
        self.assertFalse(list(self.directory.iterdir()))

    def test_directory_sync_and_post_link_failure(self):
        fsync = os.fsync
        for error in (
            OSError(errno.ENOTSUP, "unsupported"),
            OSError(errno.EIO, "failed"),
            KeyboardInterrupt(),
        ):

            def sync(fd, error=error):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise error
                fsync(fd)

            with patch.object(os, "fsync", sync):
                if getattr(error, "errno", None) == errno.ENOTSUP:
                    self.assertEqual(self.publish()["dir_synced"], 0)
                else:
                    with self.assertRaises(type(error)):
                        self.publish()
            self.assertEqual(self.target.read_bytes(), self.data)
            self.assertEqual(list(self.directory.iterdir()), [self.target])
            self.target.unlink()


if __name__ == "__main__":
    unittest.main()
