"""Reproduce the trace estimate without the private SQLite database."""

import json
import unittest

from scripts.openbind.profiling import sampler_atom_cost as cost
from scripts.openbind.profiling.hopper_checks import unique


class AtomCost(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(
            (cost.ROOT / "sampler-atom-cost.json").read_bytes(),
            object_pairs_hook=unique,
        )

    def test_archive(self):
        result = cost.report(self.data)
        self.assertEqual(
            result, (cost.ROOT / "sampler-atom-cost.md").read_text().strip()
        )
        self.assertIn("62.42 ms", result)
        self.assertIn("13.7%", result)
        self.assertIn("3,230.0", result)
        self.assertIn("3,306.0", result)
        script = cost.emit()
        self.assertIn("mode=ro&immutable=1", script)
        self.assertIn(cost.base.PIN, script)

    def test_first_step_never_counted(self):
        rows = self.data["job9359"]
        result = cost.costs(rows)
        self.assertEqual(result["kernels"], 3230)
        rows[0]["denoise"][0]["static_gpu_ns"] += 1000000
        self.assertEqual(cost.costs(rows), result)
        with self.assertRaises(ValueError):
            cost.validate(self.data)

    def test_reject_changed_boundary_and_rank(self):
        path, *_ = next(cost.small_names())
        rows = self.data["archive"][path]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            cost.validate(self.data)
        rows.reverse()
        del self.data["archive"][path]
        with self.assertRaises(ValueError):
            cost.validate(self.data)
