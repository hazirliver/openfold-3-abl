"""Test cache identity, eviction, byte checks, zero savings and backlog."""

import importlib.util
import tempfile
import unittest
from types import SimpleNamespace

from scripts.openbind.profiling import cache_cpu, cache_screen


class Reuse(unittest.TestCase):
    def test_lru(self):
        self.assertEqual(
            cache_screen.reuse("abacba", 2), [False, False, True, False, False, False]
        )

    def test_ordered_queue(self):
        p = [dict(start=2, done=8), dict(start=9, done=11)]
        c = [dict(submit=1, ready=10, request=9), dict(submit=5, ready=12, request=10)]
        self.assertEqual(cache_screen.waits(p, c, [0, 0]), [1, 2])
        self.assertEqual(cache_screen.waits(p, c, [2, 0]), [0, 0])
        with self.assertRaises(ValueError):
            cache_screen.waits(p, c, [7, 0])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
    def test_original_decoder_checked_every_time(self):
        import numpy as np

        with tempfile.TemporaryFile() as file:
            file.write(b"abcdef")
            file.flush()
            fd = file.fileno()
            values = [3]

            def decode(lib, fd, offset, info):
                return np.full(info.file_size, values[0], np.uint8)

            decoder = cache_cpu.ShadowCache(decode, 5)
            info = SimpleNamespace(file_size=3, compress_size=2, CRC=14)
            a = decoder(None, fd, 1, info)
            self.assertFalse(a.flags.writeable)
            self.assertIs(a, decoder(None, fd, 1, info))
            self.assertEqual(decoder.stats["checked_hits"], 1)
            values[0] = 9
            with self.assertRaisesRegex(ValueError, "cache hit"):
                decoder(None, fd, 1, info)
            decoder(None, fd, 2, info)
            self.assertEqual(decoder.stats["evictions"], 1)
            self.assertIsNot(a, decoder(None, fd, 1, info))
            self.assertLessEqual(decoder.used, 5)
            info.CRC += 1
            decoder(None, fd, 1, info)
            self.assertEqual(decoder.stats["checked_hits"], 1)
