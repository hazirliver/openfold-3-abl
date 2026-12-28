"""Validate schedule, source isolation and independent stack treatments."""

import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import direct_gate_probe, live_gate, live_gate_stage


class GateTraining(unittest.TestCase):
    def test_coverage(self):
        recycles = ([0, 1, 2, 3] * 46) + [1] * 11 + [0] * 5
        rows = [
            dict(
                step=201 + i,
                passes=2 + r,
                backwards=48,
                forward_checks=48 * (2 + r) if i == 0 else 0,
                backward_checks=48 if i == 0 else 0,
            )
            for i, r in enumerate(recycles)
        ]
        live_gate.validate(rows, recycles)
        with self.assertRaises(ValueError):
            live_gate.validate(rows, list(reversed(recycles)))
        for i, field in (
            (0, "backward_checks"),
            (0, "forward_checks"),
            (5, "backwards"),
            (7, "passes"),
            (198, "step"),
        ):
            bad = list(rows)
            bad[i] = dict(rows[i], **{field: 1})
            with self.assertRaises(ValueError):
                live_gate.validate(bad, recycles)

    def test_ungrouped_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = direct_gate_probe.stage(Path(tmp) / "trial")
            gate = (folder / "gate_stack.py").read_text()
            self.assertIn('("0", "gate", "direct", "both")', gate)
            self.assertIn(
                "partial(launch_direct, kernel, False)",
                (folder / "layout_stack.py").read_text(),
            )

    def test_rehearse_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = live_gate_stage.stage(Path(tmp) / "trial")
            cmd, dry = live_gate_stage.prepare(folder, "worker-0")
            self.assertNotIn("--submit", cmd)
            self.assertIn('"activation_gate": 10456', dry)
            self.assertIn(
                "self.gate_end(step)", (folder / "latency_trial.py").read_text()
            )
