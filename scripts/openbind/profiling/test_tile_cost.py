"""Check synthetic occupancy against both archived sets of arrival clocks."""

import json
import unittest

from scripts.openbind.profiling import tile_cost as cost


def counts(n, full):
    active = n**2 if full else 0
    row = dict(
        height=n, active_0=active, active_1=active, active=active, density=active / n**2
    )
    for side in cost.tiles.TILES:
        row[f"tiles_{side}"] = ((n + side - 1) // side) ** 2 if full else 0
        row[f"covered_{side}"] = active
    return cost.tiles.validate(row, n)


def fixture(full=False):
    data = cost.sync.safe_read(cost.ROOT / cost.sync.height.FILE)
    return [[counts(n, full) for n in sizes[:44]] for sizes in data["heights"]]


class TileCost(unittest.TestCase):
    def test_empty_equals_uniform_sensitivity(self):
        result = cost.analyze(fixture())
        self.assertEqual(result["timed_rank_updates"], 192)
        self.assertEqual(result["density"], 0)
        self.assertEqual(len(result["rows"]), 8)
        for row in result["rows"]:
            self.assertEqual(row["padded_fraction"], 0)
            job = row["job"]
            windows = cost.sync.safe_read(
                cost.ROOT / f"stack-power-768-sync-{job}.json"
            )["windows"]
            for key, fraction in (("ideal", 1), ("half", 0.5), ("zero", 0)):
                ms, switches = cost.sync.sensitivity(
                    windows, result["ms_per_million"], fraction
                )
                self.assertAlmostEqual(row[key]["ms"], ms)
                self.assertEqual(row[key]["switches"], switches)
        self.assertIn("139.00", cost.render(json.loads(json.dumps(result))))

    def test_dense_charges_padding(self):
        rows = [[221, 0, [[17, 1000000]]]]
        coverage = [[counts(17, True)] * 21]
        for retained in (1, 0.5, 0):
            result = cost.project(rows, coverage, 1, 16, retained)
            self.assertAlmostEqual(result["ms"], (17**2 - 32**2) / 1e6)
        dense = fixture(True)
        for row in cost.analyze(dense)["rows"]:
            self.assertGreater(row["padded_fraction"], 1)
            self.assertLess(row["ideal"]["ms"], 0)
            self.assertEqual(row["ideal"], row["zero"])

    def test_rank_reselection_depends_on_realized_saving(self):
        windows = [[221, 0, [[2000, 6500000], [1008, 4000000]]]]
        # The faster rank is dense during the timed update.
        coverage = [
            [counts(2000, True)] * 20 + [counts(2000, False)],
            [counts(1008, False)] * 20 + [counts(1008, True)],
        ]
        for retained, ms, changes in [(1, 2.5, 1), (0.5, 2, 0), (0, 0, 0)]:
            self.assertEqual(
                cost.project(windows, coverage, 1, 16, retained),
                dict(ms=ms, switches=changes),
            )

    def test_reject_misaligned_or_malformed_receipts(self):
        original = fixture()
        for bad in (original[:-1], original[::-1], [r[1:] for r in original]):
            with self.assertRaises(ValueError):
                cost.check_coverage(bad)
        for rank, step, key in [
            (0, 0, "height"),
            (5, 22, "active"),
            (7, 43, "tiles_64"),
        ]:
            row = original[rank][step]
            row[key] += 1
            with self.assertRaises(ValueError):
                cost.check_coverage(original)
            row[key] -= 1

    def test_warmup_excluded(self):
        rows = fixture()
        for rank in rows:
            rank[:20] = [counts(row["height"], True) for row in rank[:20]]
        self.assertEqual(cost.report(rows), cost.report(fixture()))
