"""Offline cross-checks using a temporary clone of the historical copy results."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import tpf_slot_share_screen as screen


class ShareScreen(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for pattern in (
            "tpf-slot-arrival-*.json",
            "tpf-slot-60-skip.json",
            "stack-power-768-sync-*.json",
            screen.arrival.sync.height.FILE,
            "stack-compile-768-followup*.json",
            "stack-compile-768-phases*.json",
        ):
            for src in screen.ROOT.glob(pattern):
                shutil.copyfile(src, self.root / src.name)
        self.source = self.root / screen.RESULT
        self.data = json.loads((self.root / screen.gate.SKIP).read_text())
        self.data["sources"] = screen.share.PINS
        self.data["proof"]["job"] = 9991
        for row in self.data["proof"]["slot_memory"]:
            row.update(storage_rebindings=row["copies"], copies=0)
        self.source.write_text(json.dumps(self.data))
        self.clock = self.root / "tpf-slot-arrival-9991.json"
        shutil.copyfile(self.root / "tpf-slot-arrival-9672.json", self.clock)

    def test_relabelled_data_does_not_pass(self):
        self.assertFalse(screen.eligible(9991, self.root))
        lines = screen.report(9991, self.root)
        self.assertIn("Defer the clean timing pair", lines)
        self.assertIn("63,360 buffers reused", lines)
        self.assertIn("+0.00 | +0.00 | 0/24 | +0.00", lines)
        self.assertIn("+94.62", lines)
        compile(screen.arrival.emit((9991,)), "reader", "exec")

    def test_invalid_sources(self):
        for job in (True, 9672, 9992):
            with self.subTest(job=job), self.assertRaises(ValueError):
                screen.eligible(job, self.root)
        self.data["proof"]["slot_memory"][0]["copies"] = 7920
        self.source.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            screen.eligible(9991, self.root)

    def test_invalid_clocks(self):
        rows = json.loads(self.clock.read_bytes())
        payload = dict(proof=self.data["proof"], rows=rows)
        self.assertEqual(screen.validate(payload, 9991, self.root), rows)
        rows["steps"][0][2][3][4] += 1
        with self.assertRaises(ValueError):
            screen.validate(payload, 9991, self.root)
        del rows["steps"][-1]
        with self.assertRaises(ValueError):
            screen._deltas(*[rows["steps"]] * 3)
