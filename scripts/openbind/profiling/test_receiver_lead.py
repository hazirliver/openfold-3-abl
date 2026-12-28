"""Checks for the ordered single-worker handoff projection."""

import json
import unittest
from pathlib import Path

from scripts.openbind.profiling import receiver_lead as lead

RECEIPT = (
    Path(__file__).resolve().parents[3]
    / "docs/research/profiling/hopper-20261225/zip16-bounded-receive-lead.json"
)


class LeadTest(unittest.TestCase):
    def setUp(self):
        self.ranks = [
            [[int(4e9), -int(30e9), 100] for _ in range(200)] for _ in range(16)
        ]
        self.data = dict(ranks=self.ranks, job=9516, depth=12)

    def test_prior_warmup_and_final(self):
        for i in (20, 199):
            self.ranks[8][i - 1][1] = -int(7e9)
            self.ranks[8][i][1:] = [int(1e9), int(1e9) + 100]
        result = lead.analyze(self.data)
        alarm = result["all"][2]
        self.assertEqual((alarm["alarms"], alarm["hits"]), (3, 2))
        self.assertEqual([h["hits"] for h in result["halves"]], [1, 1])
        self.assertEqual(alarm["recall"], 1)
        self.assertEqual(result["total_late_s"], 2)
        self.assertEqual(lead.replay(self.ranks, 12, 1)["timed_saved_ms"], 0)

    def test_deeper_queue_does_not_speed_up_busy_producer(self):
        for r in self.ranks:
            for i, row in enumerate(r):
                row[1] = -int(1e9)
                if i == 60:
                    row[1:] = [int(2e9), int(2e9) + 100]
        self.assertEqual(lead.replay(self.ranks, 16, 1)["timed_saved_ms"], 0)

    def test_delayed_refill_and_shared_wait(self):
        for r in self.ranks:
            for i in range(40, 60):
                r[i][1] = -int(46e9)
            r[60][1:] = [int(2e9), int(2e9)]
        self.assertAlmostEqual(
            lead.replay(self.ranks, 16, 1)["timed_saved_ms"], 2000 / 180
        )
        self.assertAlmostEqual(
            lead.replay(self.ranks, 16, 0.5)["timed_saved_ms"], 1000 / 180
        )

    def test_bad_receipts(self):
        for field in (dict(depth=16), dict(ranks=self.ranks[1:]), dict(job=9515)):
            with self.assertRaises(ValueError):
                lead.verify(dict(self.data, **field))
        for row in ([1, 2, 1], [0, 0, 0], [1, 0, True], [1, 0]):
            self.ranks[5][0] = row
            with self.assertRaises(ValueError):
                lead.verify(self.data)

    @unittest.skipUnless(RECEIPT.exists(), "Optional timing export")
    def test_frozen_pair(self):
        q = lead.analyze(json.loads(RECEIPT.read_text()))
        self.assertEqual(q["all"][2]["hits"], 15)
        self.assertEqual(q["all"][2]["alarms"], 95)
        baseline = q["scenarios"][1]
        self.assertEqual(baseline["late"], 16)
        self.assertEqual(baseline["timed_saved_ms"], 0)
        self.assertEqual(baseline["prior"]["violations"], 7)
        self.assertEqual(baseline["refill"]["violations"], 2)
        self.assertAlmostEqual(q["scenarios"][7]["timed_saved_ms"], 91.2363, places=4)
