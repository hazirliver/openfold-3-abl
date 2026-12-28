"""Test the private 60-slot variant without changing the 32-slot campaign."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from scripts.openbind.profiling import tpf_slot_restore as probe
from scripts.openbind.profiling.test_tpf_slot60 import receipt


def sample(cycles):
    return dict(
        receipt(cycles),
        restored=60,
        restore_tensors=180,
        delta_pairs=60,
        vjp_pairs=60,
        vjp_tensors=240,
        vjp_memory_samples=120,
        vjp_rng_checks=120,
        min_vjp_free_bytes=10 * 2**30,
    )


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.folder = probe.stage(Path(tmp) / "trial")

    def test_isolation(self):
        self.assertFalse((self.folder / "tpf_joint_route.py").exists())
        files = probe.evidence(self.folder)
        self.assertEqual(files["tpf_slot_vjp.py"], probe.STAGED)
        self.assertEqual(files["tpf_vjp_checks.py"], probe.ROUTE)
        self.assertNotEqual(files["trace_rank.py"], probe.TRACE)
        self.assertNotEqual(files["rerun.py"], probe.BASE)
        self.assertNotEqual(files["suite.py"], probe.SUITE)
        compile(probe.emit(self.folder), "reader", "exec")

    def test_full_coverage(self):
        rows = [sample(r) for r in [1, 3, 1, 2, 1] * 8]
        result = probe.collect(self.folder, rows, 9700)
        self.assertEqual(result["totals"]["vjp_tensors"], 9600)
        self.assertEqual(result["totals"]["verified_lse"], 2400)
        self.assertEqual(result["totals"]["input_content_checks"], 12000)
        self.assertEqual(result["per_rank_update"], rows)
        self.assertEqual(result["memory"]["min_vjp_free_bytes"], 10 * 2**30)
        for bad in (
            receipt(1),
            sample(0),
            dict(rows[0], vjp_pairs=59),
            dict(rows[0], vjp_rng_checks=119),
            dict(rows[0], min_vjp_free_bytes=8 * 2**30 - 1),
            dict(rows[0], input_copies=599),
            dict(rows[0], restored=True),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                probe.collect(self.folder, [bad, *rows[1:]], 9700)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("turbopairformer"),
        "CPU torch and wheel required",
    )
    def test_wheel(self):
        for name in ("test_tpf_slot_observer.py", "test_tpf_slot_vjp.py"):
            shutil.copyfile(probe.rerun.HERE / name, self.folder / name)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "scripts.openbind.profiling.test_tpf_slot_vjp",
            ],
            cwd=self.folder.parents[2],
            text=True,
            capture_output=True,
            timeout=80,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("skipped=", proc.stderr)
        self.assertIn("Ran 4 tests", proc.stderr)
