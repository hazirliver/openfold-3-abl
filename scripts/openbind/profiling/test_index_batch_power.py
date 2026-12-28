"""Check the two archived indexing matrices against timing and sensor evidence."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_power as power


def saved(seed):
    return power.card.read(power.card.ROOT / power.name(power.CASES[seed][0]))


class IndexPower(unittest.TestCase):
    def test_source(self):
        for seed, (spec, plan, module) in power.CASES.items():
            with self.subTest(seed=seed):
                script = power.emit(seed)
                draws = power.boards.DRAWS43 if seed == 43 else power.boards.DRAWS
                compile(script, "reader", "exec")
                for expected in (
                    plan,
                    f"import {module} as pair",
                    f"JOBS={spec.jobs!r}",
                    "attempt(root, pair.side(key), key)",
                    f"ROLES={spec.roles!r}",
                    f"DRAWS={draws!r}",
                    f"STAMP={saved(seed)['timing']!r}",
                ):
                    self.assertIn(expected, script)

    def test_archived(self):
        report = power.report() + "\n"
        self.assertEqual(
            report, (power.card.ROOT / "group-index-batch-768-power.md").read_text()
        )
        self.assertIn("155/180 | +227.1 | +217.4 | +197.2", report)
        self.assertIn("155/180 | +213.5 | +197.4 | +127.2", report)
        for seed, counts in [(42, [49, 48, 43, 40]), (43, [49, 39, 39, 53])]:
            data = saved(seed)
            rows = [power.by_draw(seed, data, i) for i in range(4)]
            total = power.by_draw(seed, data, None)
            self.assertEqual([r["n"] for r in rows], counts)
            self.assertEqual(sum(r["wins"] for r in rows), total["wins"])
            for field in ("saved", "idle_saved"):
                self.assertAlmostEqual(
                    sum(r[field] * r["n"] for r in rows) / 180, total[field], places=10
                )
            for row in rows:
                self.assertEqual(len(row["omitted"]), 11)
                self.assertGreater(min(row["omitted"]), 0)
                for field in ("active", "watts"):
                    self.assertGreater(row["trial"][field], row["control"][field])
            for bad in (True, 4):
                with self.assertRaises(ValueError):
                    power.by_draw(seed, data, bad)

    def test_bad_data(self):
        for seed in power.CASES:
            with self.assertRaises(ValueError):
                power.check(seed, saved(43 if seed == 42 else 42))
            for field, delta in ((0, 1), (3, 1), (4, 0.1), (5, 100), (7, -4)):
                data = saved(seed)
                data["indexed"][2][9][field] += delta
                with (
                    self.subTest(seed=seed, field=field),
                    patch.dict(power.PINS, {seed: power.boards.digest(data)}),
                    self.assertRaises(ValueError),
                ):
                    power.check(seed, data)
            data = saved(seed)
            cells = data["control"][3]
            cells[1], cells[2] = cells[2], cells[1]
            with self.assertRaises(ValueError):
                power.check(seed, data)
