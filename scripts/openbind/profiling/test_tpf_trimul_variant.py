"""CPU checks for the pinned detached triangle projection specialization."""

import hashlib
import os
import re
import sysconfig
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_trimul_variant as variant

_DEFAULT = Path(sysconfig.get_path("purelib")) / "turbopairformer"
_FILE = Path(os.environ.get("TPF_PACKAGE", _DEFAULT)) / "turbopairformer_trimul_cuda.cu"


class Contracts(unittest.TestCase):
    def test_rejections(self):
        for bad in (None, [], b"", "", "stock", 128):
            with self.assertRaisesRegex(ValueError, "pinned"):
                variant.apply(bad)
        for text in ("", "a a"):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                variant._once(text, "a", "b")
        with (
            patch.object(variant, "_generate", return_value="changed"),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            variant.apply("")

    def test_tile_coverage(self):
        # Eight warps, two row fragments, two halves and eight BF16 pairs.
        lanes = []
        for thread in range(256):
            warp, lane = divmod(thread, 32)
            for i in range(2):
                for half in range(2):
                    row = (warp & 3) * 32 + 16 * i + (lane >> 2) + 8 * half
                    for j in range(8):
                        col = (warp >> 2) * 64 + 8 * j + (lane & 3) * 2
                        lanes.extend([128 * row + col, 128 * row + col + 1])
        self.assertEqual(sorted(lanes), list(range(128**2)))
        # The alternating input planes occupy exactly the space before weights.
        planes = [0, 128 * 136]
        tiles = []
        for block in range(264):
            current = 0
            for t in range(block, 768**2 // 128, 264):
                self.assertEqual(planes[current], current * 128 * 136)
                tiles.append(t)
                current ^= 1
        self.assertEqual(sorted(tiles), list(range(4608)))


@unittest.skipUnless(_FILE.is_file(), "Set TPF_PACKAGE to the pinned local package")
class Pinned(unittest.TestCase):
    def setUp(self):
        self.source = _FILE.read_bytes().decode()
        self.trial = variant.apply(self.source)

    def test_source_and_target_pins(self):
        self.assertEqual(
            hashlib.sha256(self.trial.encode()).hexdigest(), variant.VARIANT
        )
        for value in (self.source[:-1], self.source + "\n", self.trial):
            with self.assertRaisesRegex(ValueError, "pinned"):
                variant.apply(value)
        with (
            patch.object(variant, "VARIANT", ""),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            variant.apply(self.source)

    def test_host_guard_and_scope(self):
        # Neither input nor backward changed. Only the extra shape check and
        # the two kernel references may differ anywhere after the kernel.
        start = self.source.index(variant._START)
        self.assertTrue(self.trial.startswith(self.source[:start] + variant._NOTICE))
        host = self.trial[self.trial.index(variant._WRAPPER) :]
        self.assertEqual(host.count(variant.KERNEL), 2)
        self.assertIn("B == 1 && NN == 768L * 768L && C == 128 && H == 128", host)
        self.assertLess(host.index(variant._GUARD), host.index("torch::empty"))
        restored = host.replace(variant._GUARD, "").replace(
            variant.KERNEL, variant._STOCK
        )
        self.assertTrue(restored == self.source[self.source.index(variant._WRAPPER) :])

    def test_device_arithmetic(self):
        body = self.trial[
            self.trial.index(variant._NOTICE) : self.trial.index(variant._WRAPPER)
        ]
        self.assertIn("constexpr int C = 128, H = 128;", body)
        self.assertIn("constexpr long rows = 768L * 768L, NN = rows;", body)
        self.assertIn("constexpr int ksteps = 8, ntp = 4;", body)
        self.assertNotIn("gemm_all", body)
        self.assertNotIn("shared_input_buffers", body)
        for index in ("buf", "current_buffer"):
            self.assertIn(f"shared_storage + {index} * H * position_stride", body)
        self.assertEqual(body.count("mma_16816("), 2)
        self.assertEqual(body.count("__syncthreads()"), 2)
        for token in ("int ks = 0", "int jp = 0", "int j = 0; j < 8; ++j) {"):
            self.assertRegex(body, rf"#pragma unroll\n +for \({re.escape(token)}")
        for first, last in (
            ("    // C. Normalize", "    __syncthreads();  // Publish"),
            ("          unsigned b00", "    };\n    if (C == 128"),
            ("          int c = warp_column_start", "    current_buffer ^="),
        ):
            start = self.source.index(first, self.source.index(variant._START))
            end = self.source.index(last, start)
            self.assertTrue(self.source[start:end] in body)
