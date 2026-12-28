"""Counter bounds, identity tests and stage isolation."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rescale_probe
from scripts.openbind.profiling import tpf_rescale as scale


class RescaleTests(unittest.TestCase):
    def test_count_units(self):
        n = 768 * 768 * 4
        rows = [[n, 0, 0, 0, 0, 0, 0]] + [
            [n, n, n // 2, n // 16, n // 64, n, 0] for _ in range(11)
        ]
        self.assertEqual(scale.census(rows)["fraction"], [1] + [11 / 12] * 5 + [0])
        rows[-1][3] -= 1
        with self.assertRaises(ValueError):
            scale.census(rows)
        rows[-1][3] += 1
        rows[0][1] += 1
        with self.assertRaises(ValueError):
            scale.census(rows)

    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            script = rescale_probe.render(folder)
            self.assertIn("of3-rescale", script)
            self.assertIn("tpf_rescale.py", script)
            self.assertIn(
                "profiling.tpf_rescale", (folder / "hopper.sbatch").read_text()
            )
        with self.assertRaises(ValueError):
            scale.transform(b"changed", "census")
        package = importlib.util.find_spec("turbopairformer")
        if package is None:
            self.skipTest("Optional pinned TPF package unavailable")
        path = Path(package.origin).with_name(scale.pv.SOURCE)
        src = scale.pv.variant.transform(path.read_bytes())
        for arm in (*scale.ARMS[1:], "census"):
            variant = scale.transform(src, arm)
            self.assertEqual(hashlib.sha256(variant).hexdigest(), scale.PINS[arm])
            self.assertEqual(b"of3_tiles" in variant, arm == "census")
            self.assertEqual(b"__any_sync(0xffffffffu" in variant, arm == "warp")


if __name__ == "__main__":
    unittest.main()
