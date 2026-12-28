"""Check per-draw clock reconstruction and independent depth calibration."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import zip16_effective as model


class EffectiveService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = model.card.ROOT
        cls.clocks = model.pace.inputs(root)
        cls.old = model.card.read(root / model.OLD)
        model.lead_cpu.validate(cls.old, job=9548, manifest=model.PREVIOUS)

    def test_intervals(self):
        # Targets 0, 10, 20, 30. Actual arrivals 0, 4, 12, 36.
        # Returns 2, 18, 22, 37. The last refill waits for return 18.
        cpu = [[10, 0, 0, 2], [10, -6, 5, 3], [10, -8, 0, 2], [0, 6, 1, 6]]
        training = [[0, 0, 2], [15, -11, 3], [20, -8, 2], [31, 5, 6]]
        for source, rows in ((False, training), (True, cpu)):
            self.assertEqual(model.intervals(rows, 2, cpu=source), [0, 4, 8, 18])
        cpu[-1][1] = -13
        with self.assertRaises(ValueError):
            model.intervals(cpu, 2, cpu=True)

    def test_original_and_uniform_savings(self):
        for arm in self.clocks.values():
            gaps = model.matrix(arm, cpu=False)
            for exp in model.EXPOSURE:
                for pct in (0, 2, 5):
                    altered = [[x - round(x * pct / 100) for x in row] for row in gaps]
                    expected = model.pace.simulate(arm, exposure=exp, service_pct=pct)
                    result = model.replay(
                        arm, altered, depth=arm["depth"], exposure=exp
                    )
                    self.assertEqual(result, {key: expected[key] for key in result})

    def test_rank_window_ratios(self):
        reference = [[0] + [600] * 199, [0] + [300] * 199]
        left = [[0] + [100] * 199 for _ in reference]
        right = [[0] + [130] * 19 + [85] * 24 + [100] * 156, left[1]]
        result = model.relative(reference, left, right)
        self.assertEqual(result[0], [0] + [780] * 19 + [510] * 24 + [600] * 156)
        self.assertEqual(result[1], reference[1])
        with self.assertRaises(ValueError):
            model.relative(reference, left, right[:1])

    def test_calibration(self):
        old12, old16 = (
            model.matrix(self.old[k], cpu=True) for k in ("baseline", "candidate")
        )
        arm = self.clocks["depth16"]
        # Same decoder in both 9548 arms. Any difference here is sensitive
        # to the source trace and cannot represent a measured helper gain.
        x, y = model.contrast(arm, old12, old16)
        self.assertAlmostEqual(x["ms"], 67.09, places=2)
        self.assertAlmostEqual(y["ms"], 79.79, places=2)
        self.assertEqual((x["after"]["late"], y["after"]["late"]), (10, 9))
        for key, expected in (
            ("depth16", (115.70, 130.14)),
            ("depth12", (114.08, 136.85)),
        ):
            results = model.contrast(self.clocks[key], old16, old16, depths=(12, 16))
            for got, ms in zip(results, expected, strict=True):
                self.assertAlmostEqual(got["ms"], ms, places=2)

    def test_invalid_clock(self):
        arm = self.clocks["depth16"]
        gaps = model.matrix(arm, cpu=False)
        for fault in (gaps[:15], gaps + gaps[:1], [gaps[0][:-1], *gaps[1:]]):
            with self.assertRaises(ValueError):
                model.replay(arm, fault, depth=16, exposure=1)
        for bad in (-1, True, 0.5):
            gaps[0][-1] = bad
            with self.assertRaises(ValueError):
                model.replay(arm, gaps, depth=16, exposure=1)
        with patch.object(model, "HISTORY", "0" * 64), self.assertRaises(ValueError):
            model.sources(model.card.ROOT)

    def test_paired_replay(self):
        report = model.report()
        self.assertIn("101.0 ms/update", report)
        self.assertEqual(report.count("9648 foreground → helper"), 2)
        self.assertEqual(report.count("9548 D16 gaps"), 2)
        self.assertIn("-22.9 / -34.3 | -3.7 / -5.5", report)
        self.assertIn("+15.5 / +21.0 | +3.6 / +4.9", report)
        self.assertIn("-28.6 / -28.2", report)
        with patch.object(model, "CURRENT", "0" * 64), self.assertRaises(ValueError):
            model.sources(model.card.ROOT)
        with patch.object(model, "MANIFEST", "0" * 64), self.assertRaises(ValueError):
            model.sources(model.card.ROOT)
