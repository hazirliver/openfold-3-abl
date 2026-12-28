"""Phase reporting from synthetic clocks and an archived sensor calibration."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import phase_energy
from scripts.openbind.profiling import phase_report as report
from scripts.openbind.profiling.test_phase_clock import example
from scripts.openbind.profiling.test_phase_energy import observer


class TestPhaseReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                for name, obj in (("phase", example()), ("gpu", observer(rank))):
                    (root / f"{name}-{rank:05d}.json").write_text(json.dumps(obj))
            q = phase_energy.summarize(root, 100)
        q.update(
            job=9333,
            reference_job=9310,
            core_sha256=report.rerun.PHASE_CORE,
            verified_draws=352,
            compiled_calls=11264,
        )
        for rank in q["ranks"]:
            peaks = dict(
                allocated_201_gib=20,
                reserved_201_gib=23,
                allocated_244_gib=35,
                reserved_244_gib=38,
            )
            rank.update(
                reference_seconds=22,
                trainer_seconds=24,
                peaks=peaks,
                reference_peaks=peaks,
            )
        cls.q = q

    def test_report(self):
        path = report.shape_report.ROOT / "shape-sustain.json"
        text = report.render(self.q, json.loads(path.read_bytes()))
        for piece in ("+9.09%", "24/48", "36/36", "0/12", "0/184", "192 rank"):
            self.assertIn(piece, text)

    def test_nonreconciling(self):
        report.validate(self.q)
        for k in (
            "seconds",
            "joules",
            "samples",
            "power_cap_pct",
            "sustained_both_at_90pct",
            "full_and_90pct",
        ):
            q = deepcopy(self.q)
            q["total"][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                report.validate(q)
        q = deepcopy(self.q)
        q["sync_windows"][0]["stream"]["mean_ms"] += 1
        with self.assertRaises(ValueError):
            report.validate(q)

    def test_archived_if_present(self):
        if (report.shape_report.ROOT / "stack-compile-768-phases.json").is_file():
            self.assertIn("Gradient synchronization", report.report())

    def test_background_comparison(self):
        q = deepcopy(self.q)
        q["job"] += 1
        q["receiver"] = dict(
            max_open_fds=5,
            min_fd_limit=None,
            min_free_shm_gib=3.0,
            peak_trainer_gib=2.0,
        )
        for name, n in (("warmup", 160), ("timed", 192)):
            q["receiver"][name] = dict(
                deliveries=n,
                unpinned=n * 4,
                ready=n - 1,
                wait_ms=1,
                median_wait_ms=0.5,
                p95_wait_ms=2,
                max_wait_ms=8,
                median_ready_minus_request_ms=-20,
            )
        sustain = json.loads(
            (report.shape_report.ROOT / "shape-sustain.json").read_bytes()
        )
        output = report.render(q, sustain, self.q)
        self.assertIn("191/192", output)
        self.assertIn("| timed | 768 |", output)
        self.assertIn("stack-compile-768-phases-receiver.json", output)
        with self.assertRaises(ValueError):
            report.render(q, sustain)
        for key, value in (("unpinned", 191), ("ready", 193), ("p95_wait_ms", 9)):
            changed = deepcopy(q)
            changed["receiver"]["timed"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.render(changed, sustain, self.q)
        q["ranks"][2]["reference_seconds"] += 1
        with self.assertRaises(ValueError):
            report.render(q, sustain, self.q)
