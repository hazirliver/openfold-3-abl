"""Ensure lead propagation, launch order and evidence gates are independent."""

import json
import unittest
from itertools import product

from scripts.openbind.profiling import stack_sampler_queue as q


class SamplerQueue(unittest.TestCase):
    def test_absorption(self):
        for first, second, gap, tail in product((1, 2, 5, 7), repeat=4):
            waits = [first, second]
            gaps = [100, gap, tail]
            self.assertEqual(q.lead(waits, gaps, set()), 0)
            self.assertEqual(q.lead(waits, gaps, {0}), min(first, gap))
            self.assertEqual(q.lead(waits, gaps, {1}), min(second, tail))
            self.assertEqual(
                q.lead(waits, gaps, {0, 1}), min(first + second, min(first, gap) + tail)
            )

    def test_tail(self):
        self.assertEqual(q.lead([100], [1, 0], {0}), 0)
        self.assertEqual(q.lead([100], [1, 200], {0}), 100)
        with self.assertRaises(ValueError):
            q.lead([1, 2], [0, -1, 0], {1})
        with self.assertRaises(ValueError):
            q.lead([1, 2], [0, 1, 0], {2})

    def setUp(self):
        self.key = (0, 820, 233, q.PHASE)
        self.apis = []
        self.gpu = []
        self.ref = {
            "rows": [[1, 2, 1, 5]] * 81,
            "prior_ns": 0,
            "current_ns": 164,
            "gap_ns": 656,
        }
        for i in range(82):
            pos = 10 * i
            self.apis.append((pos, pos + 1, i, "copy" if i < 81 else "kernel"))
            self.gpu.append((pos + 3, pos + 5, i, 6, i < 81))
            if i < 81:
                self.apis.append((pos + 2, pos + 7, i + 500, "sync"))

    def parse(self):
        return q.spans(self.key, self.apis, self.gpu, self.ref)

    def test_order(self):
        receipt = self.parse()
        self.assertEqual(receipt["duration_ns"], [2] * 82)
        self.assertEqual(receipt["idle_ns"], [3] + [8] * 80 + [13])

    def test_earlier_queued_work(self):
        self.gpu.append((0, 2, 1000, 4, False))
        self.ref.update(prior_ns=2, gap_ns=654)
        self.assertEqual(self.parse()["idle_ns"][0], 1)

    def test_foreign_work_between_reads(self):
        self.gpu.append((5, 8, 1000, 6, False))
        with self.assertRaises(ValueError):
            self.parse()

    def test_multiple_streams(self):
        self.gpu[2] = (23, 25, 2, 7, True)
        with self.assertRaises(ValueError):
            self.parse()

    def test_read_order_reversal(self):
        self.gpu[:2] = [(3, 5, 1, 6, True), (13, 15, 0, 6, True)]
        with self.assertRaises(ValueError):
            self.parse()

    def test_registered(self):
        raw = json.loads(
            (q.base.evidence.audit.ROOT / "stack-sampler-queue.json").read_bytes()
        )
        text = q.report(raw)
        self.assertIn("**0.47 ms**", text)
        self.assertIn("17 consecutive waits on average or 21", text)
        series = raw["updates"][0]["idle_ns"]
        series[10] += 1
        series[11] -= 1
        with self.assertRaises(ValueError):
            q.validate(raw, candidate=True)

    def test_query(self):
        code = q.emit()
        for fragment in (
            "query_only=ON",
            "immutable=1",
            "queues(db, expected)",
            q.base.PIN,
        ):
            self.assertIn(fragment, code)


if __name__ == "__main__":
    unittest.main()
