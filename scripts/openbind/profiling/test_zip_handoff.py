"""Offline queue model checks, including equivalence to the original ZIP replay."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import zip_forecast
from scripts.openbind.profiling import zip_handoff as zh


def row(rank, lead=5000, wait=300):
    worker = dict(
        create_all_features=[-lead - 200, -lead],
        create_msa_features=[-lead - 150, -lead - 50],
        collate=[-lead, -lead],
    )
    return dict(
        rank=rank, wait=[0, wait], worker=worker, arrival=wait + 400, end=wait + 600
    )


def step(**options):
    return {"221": {"ranks": [row(rank, **options) for rank in range(8)]}}


class HandoffTests(unittest.TestCase):
    def test_eligible_caps_and_lead(self):
        projections = zh.projection(step(), zh.ZERO)["depths"]["12"]
        self.assertEqual(projections["early_draws"], 8)
        self.assertEqual(
            projections["incremental_handoff_ms_per_update"],
            dict(half_early_capped=100, half_early=150, full_available_lead=300),
        )
        self.assertEqual(zh.replay(step(lead=4999), 12, fraction=0.5), (0, 0))
        for lead, expected in ((-100, 0), (0, 0), (40, 40), (800, 300)):
            value, _ = zh.replay(step(lead=lead), 12, fraction=1, lead=0)
            self.assertEqual(value, expected)

    def test_late_rank_and_next_draw(self):
        first = step()
        first["221"]["ranks"][5] = row(5, lead=-100)
        self.assertEqual(zh.replay(first, 8, fraction=1, lead=0), (0, 7))
        # Removing 300 ms advances the next request by the same amount.
        # The next batch had only 100 ms of slack and cannot advance as far.
        two = step()
        two["222"] = step(lead=100)["221"]
        self.assertEqual(zh.replay(two, 8, fraction=1, lead=0), (50, 8))

    def test_malformed_markers(self):
        for mutation in (
            lambda r: r.reverse(),
            lambda r: r.pop(),
            lambda r: r[0].update(arrival=20),
            lambda r: r[1].update(wait=[10, 0]),
            lambda r: r[2]["worker"].update(collate=[0, 1000]),
        ):
            data = step()
            mutation(data["221"]["ranks"])
            with self.assertRaises(ValueError):
                zh.replay(data, 12)

    def test_reject_changed_receipt(self):
        with (
            patch.object(zh.Path, "read_bytes", return_value=b"{}"),
            self.assertRaises(ValueError),
        ):
            zh.load()


@unittest.skipUnless(
    all((zh.EVIDENCE / name).is_file() for name in zh.PINS),
    "Archived wide ZIP and worker measurements unavailable",
)
class ArchivedTests(unittest.TestCase):
    @staticmethod
    def read(name):
        return json.loads((zh.EVIDENCE / name).read_bytes())

    def test_unchanged_handoff_matches_zip_forecast(self):
        timeline = self.read("graph-loop-prefetch-8-gc.json")["timeline"]
        d8 = self.read("zip-wide-full-parity.json")
        d12 = self.read("zip-wide-12-full-parity.json")
        self.assertEqual(zh.rates(d8, 8), zip_forecast.service(d8, 200)["elapsed"])
        for rates in (zh.ZERO, zh.rates(d8, 8), zh.rates(d12, 12)):
            for depth in (8, 12):
                self.assertAlmostEqual(
                    zh.replay(timeline, depth, rates)[0],
                    zip_forecast.replay(timeline, depth, rates),
                )

    def test_receipt_scope_and_rank_totals(self):
        d12 = self.read("zip-wide-12-full-parity.json")
        with self.assertRaises(ValueError):
            zh.rates(d12, 8)
        d12["stream"]["221_400"]["candidate"]["elapsed_s_by_rank"][3] += 1
        with self.assertRaises(ValueError):
            zh.rates(d12, 12)

    def test_archived_sensitivity(self):
        result = zh.load()
        self.assertEqual(
            result["observed_depth_8"],
            dict(
                timed_updates=180,
                timed_draws=1440,
                early_draws=1355,
                early_last_arrivals=151,
                early_last_arrival_median_wait_ms=168.819,
            ),
        )
        all_cases = result["projections"]
        field = "depth_12_to_16_ms_per_update"
        self.assertEqual(all_cases["unchanged_service"][field], 1.605)
        for depth, count in ((8, 1426), (12, 1429)):
            scenario = all_cases[f"wide_depth_{depth}_rates"]
            self.assertEqual(scenario[field], 0)
            d12 = scenario["depths"]["12"]
            self.assertEqual(d12["early_draws"], count)
            self.assertEqual(
                d12["incremental_handoff_ms_per_update"],
                dict(
                    half_early_capped=60.877,
                    half_early=75.739,
                    full_available_lead=140.926,
                ),
            )
