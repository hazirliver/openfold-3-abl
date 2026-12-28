"""Reconstruct timing excursions and check a separate observation of Python GC."""

import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import sampler_tails as tails


class SamplerTails(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = tails.sources()

    def test_cutoff_and_rank_spacing(self):
        found, gaps = tails.events(self.jobs)
        for cutoff in (400, 600):
            self.assertEqual(tails.events(self.jobs, cutoff)[0], found)
        self.assertEqual(len(found), 64)
        self.assertTrue(all(e.phase != "unassigned" for e in found))
        self.assertEqual(len({(e.job, e.i) for e in gaps}), 7)
        distances = Counter()
        for job in tails.JOBS:
            for rank in range(8):
                a, b = [e.i for e in found if e.job == job and e.rank == rank]
                distances[b - a] += 1
        self.assertEqual(distances, {13: 18, 14: 12, 15: 2})
        second, _ = tails.events(self.jobs, second=True)
        self.assertEqual(
            Counter(e.job for e in second), dict.fromkeys(tails.JOBS, 15) | {9718: 16}
        )

    def test_boundary_and_reference(self):
        # The sync threshold uses the exit relative to the latest arrival,
        # even on a rank that waited earlier in the collective.
        data = deepcopy(self.jobs)
        row = data[10007]
        index = 240 - 221
        duration = row["partition"]["steps"][index]["sync_ns"]
        threshold = 500 * tails.MS - tails.clock.offsets(row, index)[3]
        self.assertGreater(duration[3], threshold)
        for extra in (0, 1):
            duration[3] = threshold + extra
            events = tails.events(data)[0]
            self.assertEqual(sum(e.phase == "sync exit" for e in events), extra)
        del row["windows"]["intervals_ns"]["loss"]
        with self.assertRaises(ValueError):
            tails.events(data)

    def test_separate_sources(self):
        count, ms, gc_steps = tails.collections()
        self.assertEqual((count, round(ms, 1)), (16, 822.9))
        self.assertEqual(
            sorted(221 + i for i in gc_steps), [225, 226, 227, 238, 240, 241, 242]
        )
        peaks = tails.marked(tails.cadence())
        self.assertEqual(sorted(peaks), [5, 6, 7, 8, 18, 19, 20, 21])
        with patch.object(tails, "GC_PIN", ""), self.assertRaises(ValueError):
            tails.collections()
        with (
            patch.object(tails.sampler_clock, "RESULT", ""),
            self.assertRaises(ValueError),
        ):
            tails.sources()

    def test_report(self):
        text = tails.report()
        self.assertIn("228 | 7 → 7 | -841.4 | -845.7 | `run_trunk` -930.8", text)
        self.assertIn("Near peaks | 8 | 61 | -251.52 | -251.26", text)
        self.assertIn("Near shifted peaks | 5 | 0 |", text)
        self.assertIn("All | 23 | 64 | -16.34 | -15.60 | 15/23", text)
        self.assertIn("Outside flagged updates | 14 | 0 | +59.03 | +61.77", text)
        self.assertIn("Outside 9956 overlaps | 16 | 10 | -46.64 | -44.97", text)
        self.assertIn("7/7 groups", text)
