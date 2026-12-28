"""Check the crossover tape and receipts before using rank-local comparisons."""

import random
import unittest

from scripts.openbind.profiling import sampler_switch as switch


class Schedule(unittest.TestCase):
    def test_no_rng_drift_and_exact_balance(self):
        state = random.getstate()
        a, b = (switch.schedule(k) for k in ("original", "tiles"))
        self.assertEqual(state, random.getstate())
        self.assertEqual(a[:20], b[:20])
        self.assertEqual(len(a), 200)
        self.assertEqual(b[20:], [not k for k in a[20:]])
        for i in range(0, 200, 20):
            self.assertEqual(sum(a[i : i + 20]), 10)

    def test_reject_schedule_or_dispatch_drift(self):
        rows = [
            dict(step=i, graph=g, ms=1, calls=20)
            for i, g in enumerate(switch.schedule("tiles"), 201)
        ]
        data = dict(rows=rows, rank=2, role="tiles", gc=[])
        switch.validate(data, 2, "tiles")
        for field, value in (
            ("graph", not rows[21]["graph"]),
            ("ms", float("nan")),
            ("calls", 19),
        ):
            with self.assertRaises(ValueError):
                updated = [r.copy() for r in rows]
                updated[21][field] = value
                switch.validate(dict(data, rows=updated), 2, "tiles")
