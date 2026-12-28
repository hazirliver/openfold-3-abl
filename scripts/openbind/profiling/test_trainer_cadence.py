"""CPU checks for a fixed-period forecast from archived board measurements."""

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_power as trial
from scripts.openbind.profiling import test_adds16_pair_check
from scripts.openbind.profiling import trainer_cadence as cadence


class Forecast(unittest.TestCase):
    def test_strict_window(self):
        indices = cadence.marked(0.0)
        # 108 is an exact peak and 121.5 lies halfway between samples.
        self.assertEqual([i for i in indices if 105 <= i <= 111], [107, 108, 109])
        self.assertEqual([i for i in indices if 119 <= i <= 124], [120, 121, 122, 123])
        self.assertTrue(all(90 <= i < 180 for i in indices))
        self.assertEqual(indices, cadence.marked(-13.5))
        self.assertFalse(set(indices).intersection(cadence.marked(6.75)))

    def test_forecast_and_matched_contrasts(self):
        draws = cadence.SCHEDULE[43][20:]
        wave = [math.cos(2 * math.pi * (i - 2) / 13.5) for i in range(90)]
        train = [6 + draws[i] + wave[i] for i in range(90)]
        phase = cadence.fit(train, draws[:90])
        self.assertAlmostEqual(phase, 2, delta=0.15)
        # Large recycle offsets in the fitting segment cannot move the phase.
        self.assertAlmostEqual(phase, cadence.fit(wave, draws[:90]))
        peak = set(cadence.marked(phase))
        matrix = []
        for rank in range(8):
            row = []
            for i, r in enumerate(draws):
                base = train[i] if i < 90 else 10 + 2 * r
                delay = 1.5 if i in peak and rank < 4 else 0
                seconds = base + delay
                joules = 500 * base + 150 * delay
                busy = 100 * (base + 0.75 * delay) / seconds
                row.append([1, 0, 0, 0, seconds, joules, 500, busy])
            matrix.append(row)
        observed, result, shifted = cadence.analyze(matrix, draws)
        self.assertAlmostEqual(observed, phase)
        self.assertEqual(result.marked, len(peak))
        self.assertEqual(result.updates, 90)
        self.assertAlmostEqual(result.ms, 750)
        self.assertAlmostEqual(result.joules / len(peak), 112.5)
        self.assertAlmostEqual(result.watts, 150)
        self.assertAlmostEqual(result.idle / len(peak), 0.1875)
        # The half-cycle control recomputes references, including peak steps.
        other = set(cadence.marked(phase + 6.75))
        expected = mean(
            mean(
                -750 * (j in peak)
                for j in range(90, 180)
                if j not in other and draws[j] == draws[i]
            )
            for i in other
        )
        self.assertAlmostEqual(shifted.ms, expected)
        self.assertLess(shifted.ms, 0)
        # Move all holdout peaks. No future values may enter the fit.
        for row in matrix:
            row[90:] = reversed(row[90:])
        new_phase, new_peak, _ = cadence.analyze(matrix, draws)
        self.assertEqual(new_phase, phase)
        self.assertNotEqual(new_peak.ms, result.ms)

    def test_unsupported_inputs(self):
        for seconds in ([1.0] * 90, [1.0] * 91, [float("nan")] * 90):
            with self.assertRaises(ValueError):
                cadence.fit(seconds, [1] * 90)
        recycles = [int(t in cadence.marked(0.0)) for t in range(180)]
        with self.assertRaises(ValueError):
            cadence.contrast([(1, 1, 1)] * 180, recycles, 0)
        with self.assertRaises(ValueError):
            cadence.analyze([[[]] * 180] * 7, recycles)
        with self.assertRaises(ValueError):
            cadence.analyze([[[]] * 179] * 8, recycles)

    def test_ratio_of_sums(self):
        a = cadence.Effect(20, 90, 10, 1000, 1)
        b = cadence.Effect(30, 90, 6, 1800, 2)
        result = cadence.pool([a, b])
        self.assertEqual(result.ms, 320)
        self.assertEqual(result.watts, 175)
        self.assertEqual(result.updates, 180)
        self.assertIsNone(a._replace(seconds=0).watts)


class Archive(unittest.TestCase):
    def test_discovery(self):
        arms = cadence.discovery()
        self.assertEqual(len(arms), 16)
        self.assertEqual(len({a.source for a in arms}), 8)
        self.assertEqual(sum(a.ranks == 16 for a in arms), 4)
        self.assertTrue(all(a.peak.ms > 0 > a.shifted.ms for a in arms))
        peak = cadence.pool(a.peak for a in arms)
        shifted = cadence.pool(a.shifted for a in arms)
        self.assertEqual((peak.marked, peak.updates, shifted.marked), (424, 1440, 433))
        self.assertAlmostEqual(peak.ms, 337.0373103, places=5)
        self.assertAlmostEqual(peak.watts, 158.618962, places=5)
        self.assertAlmostEqual(peak.idle / peak.marked, 0.136148455, places=6)
        self.assertAlmostEqual(1000 * peak.seconds / peak.updates, 99.238764, places=5)
        self.assertAlmostEqual(shifted.ms, -248.5, delta=0.05)
        with patch.object(cadence, "prospective", side_effect=AssertionError):
            text = cadence.report()
        self.assertIn("Pooled | — | 424/1440", text)
        self.assertNotIn("Prospective", text)
        with (
            patch.object(cadence.index_reverse_power, "MATRIX", "0" * 64),
            self.assertRaises(ValueError),
        ):
            cadence.discovery()
        with (
            patch.dict(cadence.SCHEDULE, {42: cadence.SCHEDULE[43]}),
            self.assertRaises(ValueError),
        ):
            cadence.discovery()

    def test_prospective_gate(self):
        # Synthetic additions labels on archived two-node observations exercise
        # the full validator before new measurements are available.
        card = cadence.card
        pair, blocks = test_adds16_pair_check.fixture()
        data = card.read(card.ROOT / (cadence.index16_pair_power.STEM + "-power.json"))
        data.update(
            timing=cadence.boards.digest(pair),
            blocks=cadence.boards.digest(blocks),
            original=data.pop("control"),
            fused=data.pop("indexed"),
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shape = "stack16-optimizer-768.json"
        shutil.copyfile(card.ROOT / shape, root / shape)
        for suffix, receipt in (
            ("pair", pair),
            ("pair-blocks", blocks),
            ("power", data),
        ):
            (root / f"{trial.STEM}-{suffix}.json").write_text(json.dumps(receipt))
        prior = cadence.discovery()
        with (
            patch.object(card, "ROOT", root),
            patch.object(cadence, "discovery", return_value=prior),
        ):
            for bad in ("", "0" * 64):
                with patch.object(trial, "MATRIX", bad), self.assertRaises(ValueError):
                    cadence.prospective()
            with patch.object(trial, "MATRIX", cadence.boards.digest(data)):
                arms = cadence.prospective()
                self.assertEqual(
                    [a.job for a in arms], list(test_adds16_pair_check.JOBS)
                )
                self.assertEqual([a.peak for a in arms], [a.peak for a in prior[-4:-2]])
                text = cadence.report(True)
                self.assertIn("Both arms met", text)
                self.assertIn("Pooled | — | 424/1440", text)
                self.assertIn("Pooled | — | 56/180", text)
                arms[1] = arms[1]._replace(peak=arms[1].shifted)
                with patch.object(cadence, "prospective", return_value=arms):
                    self.assertIn("At least one arm missed", cadence.report(True))
