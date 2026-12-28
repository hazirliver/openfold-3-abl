"""CPU tests with temporary numeric NPZs and no application imports."""

import importlib.util
import io
import os
import random
import struct
import tempfile
import threading
import unittest
import weakref
import zipfile
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import zip_overlap as zo


class _Archive:
    def __init__(self, archive):
        self._archive = archive

    def __getattr__(self, name):
        return getattr(self._archive, name)

    def open(self, *args, **kwargs):
        return self._archive.open(*args, **kwargs)


class ScopeTest(unittest.TestCase):
    def test_budget_and_no_work(self):
        self.assertEqual(zo.LIMIT, 768 << 20)
        for bad in (True, -1, zo.LIMIT + 1, 1.0):
            with self.assertRaises(ValueError):
                zo.Overlap([], budget=bad)
        with self.assertRaises(TypeError):
            zo.Overlap("not-a-list.npz")
        for paths, budget in (([], zo.LIMIT), (["unused.npz"], 0)):
            with (
                patch.object(threading.Thread, "start") as start,
                zo.Overlap(paths, budget) as ctx,
            ):
                start.assert_not_called()
                self.assertEqual(ctx.stats()["service_ns"], 0)
            with self.assertRaises(RuntimeError):
                ctx.__enter__()

    def test_unavailable(self):
        with (
            patch.object(threading.Thread, "start", side_effect=RuntimeError),
            zo.Overlap(["absent.npz"]) as ctx,
        ):
            self.assertEqual(ctx.stats()["errors"], 1)
        self.assertEqual(set(ctx.stats()), set(zo.COUNTERS))
        self.assertTrue(all(type(x) is int and x >= 0 for x in ctx.stats().values()))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
class OverlapTest(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "first.npz"
        self.second = self.path.with_name("second.npz")
        self.a = np.arange(1024, dtype=np.int32)
        self.b = self.a[::-1]
        np.savez_compressed(self.path, a=self.a, b=self.b)
        np.savez_compressed(self.second, c=self.a)
        with zipfile.ZipFile(self.path) as z:
            first = z.infolist()[0]
            self.cost = first.compress_size + first.file_size
        zo.zs._worker.cache_clear()
        self.addCleanup(zo.zs._worker.cache_clear)

    def read(self, ctx, path=None, wide=False):
        with self.np.load(path or self.path, allow_pickle=False) as arrays:
            arrays.zip = ctx.wrap(_Archive, wide=wide)(arrays.zip)
            for key in arrays.files:
                self.np.testing.assert_array_equal(
                    arrays[key], self.b if key == "b" else self.a
                )

    def native(self):
        if zo.zs._library() is None:
            self.skipTest("Optional libdeflate unavailable")

    def test_ordered_no_helper_array_parsing_or_rng(self):
        self.native()
        np = self.np
        rng = random.getstate(), np.random.get_state()
        main = threading.current_thread()
        calls, readers = [], []
        inflate = zo.zs._inflate
        read_array = np.lib.format.read_array

        def decode(*args):
            calls.append(threading.current_thread())
            return inflate(*args)

        def parse(*args, **kwargs):
            readers.append(threading.current_thread())
            return read_array(*args, **kwargs)

        early = perf_counter_ns()
        with (
            patch.object(zo.zs, "_inflate", decode),
            patch.object(np.lib.format, "read_array", parse),
            zo.Overlap([self.path, self.second]) as ctx,
        ):
            self.read(ctx, wide=True)
            self.read(ctx, self.second)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(set(calls)), 1)
        self.assertNotIn(main, calls)
        self.assertFalse(calls[0].is_alive())
        self.assertEqual(readers, [main] * 3)
        self.assertEqual(random.getstate(), rng[0])
        np.testing.assert_equal(np.random.get_state(), rng[1])
        counts = ctx.stats()
        self.assertEqual(counts["hits"], 3)
        self.assertEqual(counts["staged"], 3)
        self.assertEqual(counts["errors"] + counts["fallback"], 0)
        self.assertGreater(counts["service_ns"], 0)
        self.assertEqual(ctx.before(early), 0)
        self.assertEqual(ctx.before(ctx._start + 1), 1)
        self.assertEqual(ctx.before(perf_counter_ns()), counts["service_ns"])
        self.assertFalse(any(zo.zs.stats().values()))
        counts.clear()
        self.assertEqual(tuple(ctx.stats()), zo.COUNTERS)

    def test_prefix_budget_and_wide_fallback(self):
        self.native()
        for cap, hits in ((self.cost - 1, 0), (self.cost, 1)):
            zo.zs._worker.cache_clear()
            with zo.Overlap([self.path, self.second], cap) as ctx:
                self.read(ctx, wide=True)
                self.read(ctx, self.second, wide=True)
            counts = ctx.stats()
            self.assertEqual(counts["hits"], hits)
            self.assertEqual(counts["fallback"], 3 - hits)
            self.assertEqual(zo.zs.stats()["native_members"], 3 - hits)
            self.assertEqual(counts["over_budget"], 1)
            self.assertEqual(
                counts["input_bytes"] + counts["output_bytes"], hits * self.cost
            )

    def test_ineligible_and_absent(self):
        with (
            patch.object(zo.zs, "_library", return_value=None),
            zo.Overlap([self.path]) as ctx,
        ):
            self.read(ctx)
        self.assertEqual(ctx.stats()["fallback"], 2)
        with zo.Overlap([self.path.with_suffix(".missing")]) as ctx:
            self.read(ctx)
        self.assertEqual(ctx.stats()["errors"], 1)
        self.assertEqual(ctx.stats()["hits"], 0)
        self.np.savez(self.second, c=self.a)
        with zo.Overlap([self.second]) as ctx:
            self.read(ctx, self.second)
        self.assertEqual(ctx.stats()["staged"], 0)
        self.assertEqual(ctx.stats()["fallback"], 1)

    def test_order_or_file_mismatch(self):
        self.native()
        with zo.Overlap([self.path]) as ctx, zipfile.ZipFile(self.path) as z:
            reader = ctx.wrap(_Archive)(z)
            for info in reversed(z.infolist()):
                with reader.open(info) as stream:
                    self.assertEqual(stream.read(), z.read(info))
        self.assertEqual(ctx.stats()["fallback"], 2)
        for action in ("replace", "touch", "other", "memory"):
            with self.subTest(action=action), zo.Overlap([self.path]) as ctx:
                ctx._thread.join(5)
                self.assertEqual(ctx.stats()["staged"], 2)
                path = self.path
                if action == "replace":
                    tmp = path.with_suffix(".new")
                    tmp.write_bytes(path.read_bytes())
                    os.replace(tmp, path)
                elif action == "touch":
                    os.utime(path, ns=(1, 1))
                elif action == "other":
                    path = self.second
                else:
                    path = io.BytesIO(path.read_bytes())
                self.read(ctx, path)
                self.assertEqual(ctx.stats()["hits"], 0)
                self.assertTrue(ctx._queue.empty())

    def test_corrupt_data_and_decoder_error(self):
        self.native()
        with (
            patch.object(zo.zs, "_inflate", side_effect=MemoryError),
            zo.Overlap([self.path]) as ctx,
        ):
            self.read(ctx)
        self.assertEqual(ctx.stats()["errors"], 1)
        self.assertEqual(ctx.stats()["fallback"], 2)
        self.assertEqual(
            ctx.stats()["input_bytes"] + ctx.stats()["output_bytes"], self.cost
        )
        data = bytearray(self.path.read_bytes())
        # Matching but incorrect CRC values in the local and central headers.
        data[14] ^= 1
        data[data.index(zipfile.stringCentralDir) + 16] ^= 1
        self.path.write_bytes(data)
        with zo.Overlap([self.path]) as ctx, self.assertRaises(zipfile.BadZipFile):
            self.read(ctx)
        self.assertEqual(ctx.stats()["errors"], 1)
        self.assertEqual(ctx.stats()["hits"], 0)

    def test_duplicate_zip64_and_local_header_mismatch(self):
        self.native()
        data = bytearray(self.path.read_bytes())
        with zipfile.ZipFile(self.path) as z:
            for info in z.infolist():
                struct.pack_into(
                    "<II",
                    data,
                    info.header_offset + 18,
                    info.compress_size,
                    info.file_size,
                )
        self.path.write_bytes(data)
        with zo.Overlap([self.path]) as ctx:
            self.read(ctx)
        self.assertEqual(ctx.stats()["hits"], 2)
        # The regular reader uses the central size and accepts this local
        # mismatch. The helper must turn it over to the configured reader.
        data[18] ^= 1
        self.path.write_bytes(data)
        with zo.Overlap([self.path]) as ctx:
            self.read(ctx)
        self.assertEqual(ctx.stats()["hits"], 0)
        self.assertEqual(ctx.stats()["errors"], 1)
        with zo.Overlap([self.path]) as ctx, self.assertRaises(zipfile.BadZipFile):
            self.read(ctx, wide=True)

    def test_wait_and_consumer_abort(self):
        self.native()
        released = threading.Event()
        refs = []
        inflate = zo.zs._inflate

        def decode(*args):
            if not released.wait(5):
                raise TimeoutError
            data = inflate(*args)
            refs.append(weakref.ref(data))
            return data

        class Queue(zo.SimpleQueue):
            def get(self):
                released.set()
                return super().get()

        with (
            patch.object(zo, "SimpleQueue", Queue),
            patch.object(zo.zs, "_inflate", decode),
            self.assertRaisesRegex(RuntimeError, "caller"),
            zo.Overlap([self.path, self.second]) as ctx,
            zipfile.ZipFile(self.path) as z,
            ctx.wrap(_Archive)(z).open("a.npy") as stream,
        ):
            view = stream.raw.view
            self.assertEqual(stream.read(6), b"\x93NUMPY")
            raise RuntimeError("caller")
        self.assertGreater(ctx.stats()["wait_ns"], 0)
        self.assertFalse(ctx._thread.is_alive())
        self.assertTrue(refs and all(ref() is None for ref in refs))
        with self.assertRaises(ValueError):
            len(view)


if __name__ == "__main__":
    unittest.main()
