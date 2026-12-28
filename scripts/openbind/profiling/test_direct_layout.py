"""Projection strides, alias checks and pinned staging for the 768-only replay."""

import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import direct_layout as direct
from scripts.openbind.profiling import tpf_wave


class LayoutTests(unittest.TestCase):
    def test_views(self):
        import torch

        # One representative gradient and three aliased inputs save CPU RAM.
        t = torch.empty((1, 768, 4, 768, 32), dtype=torch.bfloat16)
        packed = torch.empty_like(t)
        for p, h, r, c in ((0, 0, 0, 0), (223, 1, 63, 31), (767, 3, 767, 31)):
            t[0, p, h, r, c] = p + h + r + c
            src = ((p * 4 + h) * 768 + r) * 32 + c
            dst = (
                (src // (4 * 768 * 32) * 768 + src // 32 % 768) * 4
                + src // (768 * 32) % 4
            ) * 32 + src % 32
            self.assertEqual(dst, ((p * 768 + r) * 4 + h) * 32 + c)
            packed.view(-1)[dst] = t.view(-1)[src]
        bias = object()
        logical = direct.as_logical((packed, packed, packed, bias))
        actual = direct.projections(logical, True, True)
        expected = direct.projections((t, t, t, bias), False, True)
        for p, h, r, c in ((0, 0, 0, 0), (223, 1, 63, 31), (767, 3, 767, 31)):
            index = (0, p, r, h * 32 + c)
            self.assertEqual(actual[0][index].item(), expected[0][index].item())
        self.assertIs(actual[-1], bias)
        with self.assertRaises(ValueError):
            direct.projections(logical, False, True)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shell = direct.render(folder)
            self.assertIn("of3-direct-qkv", shell)
            probe = runpy.run_path(str(folder / "tpf_wave.py"))
            self.assertEqual(probe["MODES"], direct.MODES)
            self.assertEqual(len(probe["ORDERS"]), 20)
            with self.assertRaises(ValueError):
                probe["stores"](b"invalid")
            try:
                import importlib.util

                package = importlib.util.find_spec("turbopairformer")
            except ImportError:
                package = None
            if package is not None:
                path = Path(package.origin).with_name(tpf_wave.sr.SOURCE)
                if path.is_file():
                    src = probe["stores"](probe["transform"](path.read_bytes()))
                    self.assertEqual(hashlib.sha256(src).hexdigest(), direct.DIRECT_PIN)


if __name__ == "__main__":
    unittest.main()
