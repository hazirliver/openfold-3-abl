"""Check the generated observer without importing it into the test process."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from scripts.openbind.profiling import tpf_slot60 as probe
from scripts.openbind.profiling.test_tpf_slot_inputs import example


def receipt(cycles):
    row = example(cycles)
    row.update(
        first_block=18,
        blocks=30,
        slots=60,
        no_grad=60 * cycles,
        retained_bytes=60 * 297 * 2**20,
        memory_samples=242,
        input_content_checks=300,
        input_copies=600,
        host_memory_samples=1200,
        input_retained_bytes=60 * 780 * 768**2,
        launches=(2 + cycles) * 60,
        rng_checks=(2 + cycles) * 60,
    )
    for field in (
        "forward",
        "recompute",
        "replay_rng_checks",
        "verified_outputs",
        "verified_lse",
        "verified_shadow",
        "released",
        "input_released",
        "verified_q",
        "verified_k",
        "verified_v",
        "verified_mask",
        "verified_bias",
    ):
        row[field] = 60
    return row


class SlotDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.folder = probe.stage(Path(tmp) / "trial")

    def test_memory_and_schedule(self):
        rows = [receipt(c) for c in [1, 3, 1, 2, 1] * 8]
        summary = probe.collect(self.folder, rows, 9702)
        self.assertEqual(summary["totals"]["verified_shadow"], 2400)
        self.assertEqual(summary["totals"]["input_content_checks"], 12000)
        self.assertEqual(summary["memory"]["retained_bytes"], 17820 * 2**20)
        for fault in (
            receipt(0),
            example(1),
            dict(rows[0], verified_mask=59),
            dict(rows[0], min_free_bytes=8 * 2**30 - 1),
            dict(rows[0], min_host_headroom_bytes=32 * 2**30 - 1),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                probe.collect(self.folder, [fault] + rows[1:], 9702)

    def test_reject_changed_source(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "tpf_slot_observer.py").write_text("# unexpected")
        with self.assertRaises(ValueError):
            probe.adapt(tmp)
        self.assertEqual(
            probe.rerun.sha(probe.rerun.HERE / "tpf_slot_observer.py"),
            probe.rerun.SLOT_OBSERVER,
        )

    @unittest.skipUnless(find_spec("torch"), "CPU torch unavailable")
    def test_generated_tracker(self):
        for filename in ("test_tpf_slot_inputs.py", "test_tpf_slot_observer.py"):
            shutil.copyfile(probe.rerun.HERE / filename, self.folder / filename)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "scripts.openbind.profiling.test_tpf_slot_inputs.ReplayTests.test_live_launch_coverage_and_early_stop",
            ],
            cwd=self.folder.parents[2],
            capture_output=True,
            text=True,
            timeout=80,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("skipped=", proc.stderr)
