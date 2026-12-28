"""Verify refill shifts, warmup and preservation of ordered releases."""

import unittest

from scripts.openbind.profiling import paced_delivery as queue


def fixture():
    # One draw per second with an initial queue of twelve and 0.2 s slack.
    stride = 1_000_000_000
    return [
        [
            dict(
                step=i + 201,
                service_ns=stride,
                handoff_ns=0,
                start_ns=i * stride,
                request_ns=(i + 1) * stride + 200_000_000,
                lead_ns=200_000_000,
                submit_ns=0 if i < 12 else (i - 11) * stride + 200_000_000,
            )
            for i in range(200)
        ]
        for _ in range(8)
    ]


class Pacing(unittest.TestCase):
    def test_serial_reconstruction_and_advance(self):
        rows = fixture()
        control = queue.replay(rows, {})
        self.assertEqual(control["advance_s"], 0)
        self.assertEqual(control["late_draws"], 0)
        faster = queue.replay(rows, {}, 100)
        self.assertAlmostEqual(faster["advance_s"], 0.3)
        self.assertAlmostEqual(faster["sum_update_max_s"], 17.7)
        rows[1][30]["lead_ns"] += 1
        with self.assertRaises(ValueError):
            queue.replay(rows, {})

    def test_second_worker_cannot_skip_a_delayed_draw(self):
        rows = fixture()
        pool = {r: [200_000_000] * 200 for r in (2, 3)}
        pool[2][20] = 2_000_000_000
        result = queue.replay(rows, pool)
        self.assertEqual(result["late_updates"], 1)
        self.assertAlmostEqual(result["advance_s"], -0.8)
        self.assertEqual(result["late_by_rank"][2], 1)
        rows[0][12]["submit_ns"] -= 1
        with self.assertRaises(ValueError):
            queue.replay(rows, pool)
