"""CPU coverage and optional pinned source checks for the wide input replay."""

import hashlib
import os
import sysconfig
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_trimul_input_variant as variant

_DEFAULT = Path(sysconfig.get_path("purelib")) / "turbopairformer"
_FILE = Path(os.environ.get("TPF_PACKAGE", _DEFAULT)) / "turbopairformer_trimul_cuda.cu"


class Contracts(unittest.TestCase):
    def test_rejections(self):
        for bad in (None, [], "", 123, b"foreign", "foreign"):
            with self.assertRaisesRegex(ValueError, "pinned"):
                variant.apply(bad)
        for text in ("", "a a"):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                variant._replace(text, "a", "b")
        with (
            patch.object(variant, "_generate", return_value="foreign"),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            variant.apply("")

    def test_persistent_loop_and_norm(self):
        tiles = [t for block in range(132) for t in range(block, 768**2 // 64, 132)]
        self.assertEqual(sorted(tiles), list(range(9216)))
        rows = [4 * warp + i for warp in range(16) for i in range(4)]
        self.assertEqual(rows, list(range(64)))
        self.assertEqual(2 * (640 * 136 + 64 * 136 + 2 * 128 * 72), variant.SHARED)
        self.assertEqual(variant.SHARED, 228352)

    def test_weight_staging(self):
        # Recover the old per-slice source row for all five weight matrices.
        writes = []
        for thread in range(512):
            for i in range(thread, 640 * 16, 512):
                col, q = divmod(i, 16)
                group, rem = divmod(col, 80)
                projection = rem >> 4
                channel = group * 16 + (rem & 15)
                old_slice, local_col = divmod(col, 160)
                old_channel = old_slice * 32 + local_col // 80 * 16 + (local_col & 15)
                self.assertEqual(channel, old_channel)
                self.assertEqual(projection, local_col % 80 // 16)
                self.assertEqual((col * 136 + 8 * q) % 8, 0)
                writes.append((projection * 128 + channel) * 16 + q)
        self.assertEqual(sorted(writes), list(range(640 * 16)))

    def test_gate_exchange_and_channel_major_stores(self):
        # Tag each rounded BF16 with its intended linear coordinate. The sign
        # bit also exercises both halves of the unsigned 32-bit lane exchange.
        ab = [None] * (128 * 72)
        gate = [None] * (64 * 128)
        for warp in range(16):
            for i in range(2):
                for half in range(2):
                    fragments = []
                    for lane in range(32):
                        r = (warp & 1) * 32 + i * 16 + (lane >> 2) + 8 * half
                        c = (warp >> 1) * 16 + 2 * (lane & 3)
                        pairs = [0, 0]
                        for jp in range(2):
                            for q in range(2):
                                h = c + 8 * jp + q
                                tag = 0x8000 + r * 128 + h
                                self.assertIsNone(ab[h * 72 + r])
                                ab[h * 72 + r] = tag
                                pairs[jp] |= tag << (16 * q)
                        fragments.append((r, pairs))
                    for lane, (r, (lo, hi)) in enumerate(fragments):
                        k = lane & 3
                        peer_row, peer = fragments[lane ^ 1]
                        self.assertEqual(peer_row, r)
                        other = peer[0 if (lane ^ 1) & 1 else 1]
                        words = (other, hi) if k & 1 else (lo, other)
                        col = (warp >> 1) * 16 + 8 * (k & 1) + 2 * (k & 2)
                        self.assertEqual(col % 4, 0)
                        for j, word in enumerate(words):
                            off = r * 128 + col + 2 * j
                            self.assertEqual(gate[off : off + 2], [None, None])
                            gate[off : off + 2] = [word & 65535, word >> 16]
        self.assertEqual(gate, list(range(0x8000, 0x8000 + 8192)))
        written = []
        for thread in range(512):
            for idx in (thread, thread + 512):
                h, r = idx >> 3, (idx & 7) * 8
                offset = 72 * h + r
                self.assertEqual(offset % 8, 0)
                self.assertEqual(ab[offset : offset + 8], gate[128 * r + h :: 128][:8])
                written.extend(h * 64 + r + j for j in range(8))
        self.assertEqual(sorted(written), list(range(8192)))


@unittest.skipUnless(_FILE.is_file(), "Set TPF_PACKAGE to the pinned local package")
class Pinned(unittest.TestCase):
    def setUp(self):
        self.stock = _FILE.read_bytes().decode()
        self.trial = variant.apply(self.stock)

    def test_pins_and_scope(self):
        self.assertEqual(
            hashlib.sha256(self.trial.encode()).hexdigest(), variant.VARIANT
        )
        for text in (self.stock[:-1], self.stock + "\n", self.trial):
            with self.assertRaisesRegex(ValueError, "pinned"):
                variant.apply(text)
        prefix = self.stock[: self.stock.index(variant._START)]
        suffix = self.stock[
            self.stock.index("\n}\n", self.stock.index(variant._WRAPPER)) :
        ]
        self.assertTrue(self.trial.startswith(prefix) and self.trial.endswith(suffix))
        self.assertEqual(self.trial.count(variant.KERNEL), 3)
        host = self.trial[self.trial.index(variant._WRAPPER) : -len(suffix)]
        self.assertIn("B == 1 && NN == 768L * 768L && C == 128 && H == 128", host)
        self.assertLess(host.index(variant._GUARD), host.index("torch::empty"))
        self.assertIn(
            "check_dynamic_shared_memory_limit(shared_bytes, device, op)", host
        )
        self.assertIn("static_assert(shared_bytes == 228352)", host)
        self.assertIn("int S = 1;", host)
        self.assertIn("std::min(tiles, (long)sm_count)", host)
        self.assertIn("<<<grid, dim3(512), shared_bytes, stream>>>", host)

    def test_original_arithmetic(self):
        start = self.stock.index(variant._START)
        trial = self.trial[start : self.trial.index(variant._WRAPPER)]
        self.assertIn("__launch_bounds__(512, 1)", trial)
        self.assertEqual(trial.count("__syncthreads();"), 2)
        self.assertNotIn("shared_gate_logits", trial)
        self.assertNotIn("channel_slice", trial)
        self.assertIn("__shfl_xor_sync(FULL, (k & 1) ? lo : hi, 1)", trial)
        for first, last in (
            ("        float v[4];", "        if (lane_id == 0"),
            ("          __nv_bfloat162 p0", "          if (zln_out"),
            ("    const int warp_row_start", "    // D. Form"),
        ):
            begin = self.stock.index(first, start)
            stop = self.stock.index(last, begin)
            self.assertTrue(self.stock[begin:stop] in trial)
        for a in ("a", "b"):
            for h, mask in (("0", "lo"), ("1", "hi")):
                self.assertIn(
                    f"__float2bfloat16(__fdividef({a}p{h}, 1.f + __expf(-{a}g{h}))"
                    f" * m_{mask})",
                    trial,
                )
                self.assertIn(f"__bfloat16_as_ushort(__float2bfloat16(g{h}))", trial)
