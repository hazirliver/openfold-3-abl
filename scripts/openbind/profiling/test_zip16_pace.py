"""Check actual delivery clocks plus cases where the bottleneck is known."""

import unittest
from copy import deepcopy

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import zip16_pace as pace


class QueueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pace.inputs(card.ROOT)

    def test_reproduce(self):
        for key, late in (("depth16", 8), ("depth12", 13)):
            for exposed in (1, 0.5):
                result = pace.simulate(self.data[key], exposure=exposed)
                self.assertEqual(result["late"], late)
                self.assertEqual((result["timed_ms"], result["total_s"]), (0, 0))
        self.assertIn("9602 · 16", pace.report(card.ROOT))

    def test_bad_measurements(self):
        pair = card.read(card.ROOT / f"{pace.STEM}.json")
        waits = card.read(card.ROOT / f"{pace.STEM}-waits.json")
        for i, field, difference in (
            (0, 0, 1),
            (22, 0, -500 * pace.NS),
            (17, 1, 500 * pace.NS),
            (20, 1, -1),
            (21, 2, 1),
            (22, 2, 3),
        ):
            data = deepcopy(self.data)
            data["depth16"]["ranks"][9][i][field] += difference
            with self.subTest(i=i, field=field), self.assertRaises(ValueError):
                pace.validate(data, pair, waits)
        data = deepcopy(self.data)
        data["depth16"]["ranks"].pop()
        with self.assertRaises(ValueError):
            pace.validate(data, pair, waits)

    def test_wait_displaces_next_request(self):
        # A 1 Hz producer already 200 ms ahead. Only the initial lead and
        # the final (post-delivery) saving survive 180 faster trainer steps.
        rows = [[i * pace.NS, -200_000_000, 0] for i in range(200)]
        arm = dict(depth=16, ranks=[rows, rows])
        changed = pace.simulate(arm, step_ms=50)
        self.assertAlmostEqual(changed["total_s"], 0.25)
        self.assertEqual(changed["late"], 2 * 175)
        faster = pace.simulate(arm, step_ms=50, service_pct=5)
        self.assertAlmostEqual(faster["total_s"], 9.0)
        self.assertEqual(faster["late"], 0)
        one = pace.simulate(arm, step_ms=50, service_pct=5, focus=(0,))
        self.assertAlmostEqual(one["total_s"], 0.25)
        self.assertEqual(one["late_by_rank"], [0, 175])

    def test_depth_limited(self):
        # Producer ready just after every previous consumption. Advancing
        # startup alone cannot increase lead beyond the one available slot.
        rows = [[i * pace.NS, -900_000_000, 0] for i in range(200)]
        arm = dict(depth=1, ranks=[rows])
        for head in (0, 1, 30):
            trial = pace.simulate(arm, step_ms=100, head_s=head)
            self.assertAlmostEqual(trial["total_s"], 18.0)
            self.assertEqual(trial["late"], 0)

    def test_live_interaction(self):
        fast = [pace.simulate(self.data[f"depth{d}"], step_ms=50) for d in (12, 16)]
        self.assertAlmostEqual(fast[0]["timed_ms"], 2.5, places=1)
        self.assertAlmostEqual(fast[1]["timed_ms"], 31.11, places=2)
        for kw in (
            dict(exposure=0),
            dict(head_s=-1),
            dict(service_pct=100),
            dict(focus=[16]),
            dict(step_ms=500),
        ):
            with self.assertRaises(ValueError):
                pace.simulate(self.data["depth16"], **kw)
