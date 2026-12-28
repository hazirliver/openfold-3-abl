"""Exercise the archival join and the portable numeric result independently."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import zip_index_retained_phases as phases


class RetainedPhases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = phases.ROOT / f"{phases.STEM}-phases.json"
        cls.data = phases.waits.card.read(path) if path.is_file() else phases.collect()

    def test_report_without_markers(self):
        with patch.object(phases, "historical", side_effect=AssertionError):
            text = phases.report(self.data)
        for value in (
            "260 | 2 | 13.91 | 11.79 | 2.19 | Structure",
            "385 | 3 | 14.09 | 2.79 | 10.91 | MSA",
            "12.26 s at those positions",
            "139 other draws",
            "14.20 s ahead",
            "5.27 s ahead",
            "1,417 positions",
            "Control | -0.069 | +0.955 | +0.009",
            "Trial | -0.053 | +0.961 | +0.009",
        ):
            self.assertIn(value, text)
        self.assertEqual(len(self.data["late_us"]), 7)

    def test_reject_changed_summary(self):
        for key in self.data:
            data = deepcopy(self.data)
            data[key] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                phases.report(data)
        with self.assertRaises(ValueError):
            phases.check(self.data | {"unknown": 1})

    def test_gap_includes_lag_change(self):
        # Earlier demand plus a transition from early to late delivery.
        rows = [(2.5, 0, -1_000_000_000), (4.0, 500_000_000, 500_000_000)]
        self.assertEqual(phases.gap(rows, 202), 4)

    def test_originals(self):
        paths = [phases.ROOT / f"{name}.json" for name in phases.SOURCES]
        if not all(p.exists() for p in paths):
            self.skipTest("Full worker traces are optional in the portable suite")
        self.assertEqual(phases.collect(), self.data)
        data = phases.waits.card.read(paths[0])
        rows = data["timeline"]["221"]["ranks"]
        rows.reverse()
        with self.assertRaises(ValueError):
            phases.trace(data)
        rows.reverse()
        rows[0]["worker"]["create_msa_features"][1] += 50
        with self.assertRaises(ValueError):
            phases.trace(data)

    def test_wrong_trace(self):
        with (
            patch("pathlib.Path.read_bytes", return_value=b"{}"),
            self.assertRaises(ValueError),
        ):
            phases.historical(phases.ROOT)
