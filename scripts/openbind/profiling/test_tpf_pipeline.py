"""Check lookahead and the fifth warp on the pinned translation unit."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rescale_probe
from scripts.openbind.profiling import tpf_pipeline as p


class Pipeline(unittest.TestCase):
    def test_manifest_and_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            script = rescale_probe.render(folder, pipeline=True)
            self.assertIn("of3-pipeline", script)
            self.assertIn("tpf_pipeline.py", script)
            self.assertIn(
                "profiling.tpf_pipeline", (folder / "hopper.sbatch").read_text()
            )
        self.assertEqual(len({tuple(r) for r in p.ORDERS}), 24)
        with self.assertRaises(ValueError):
            p.transform(b"wrong", "producer")

    def test_pinned_edits(self):
        package = importlib.util.find_spec("turbopairformer")
        if package is None:
            self.skipTest("Optional pinned TPF package unavailable")
        path = Path(package.origin).with_name(p.pv.SOURCE)
        src = p.pv.variant.transform(path.read_bytes())
        for arm in p.ARMS[1:]:
            code = p.transform(src, arm)
            self.assertEqual(hashlib.sha256(code).hexdigest(), p.PINS[arm])
            self.assertEqual(
                code.count(b"__syncthreads()"), src.count(b"__syncthreads()")
            )
            self.assertEqual(
                code.count(b"threadIdx.x == kThreads"), 3 if arm == "producer" else 0
            )
            self.assertEqual(
                code.count(b"mbarrier_init(&") - src.count(b"mbarrier_init(&"),
                3 if arm == "three" else 0,
            )
        self.assertEqual(p.SHARED["three"] - p.SHARED["joint"], 2 * 64 * (32 + 32 + 64))
        self.assertEqual(p.THREADS["producer"], 5 * 32)
