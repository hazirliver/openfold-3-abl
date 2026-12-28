"""Offline checks for the joint GC, worker service and queue model."""

import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import zip_gc as model
from scripts.openbind.profiling.test_zip_handoff import step


class QueueTests(unittest.TestCase):
    def test_eligible_after_advancing_request(self):
        data = step(lead=4900, wait=400)
        for row in data["221"]["ranks"]:
            row["wait"][0] = 100
        for pre, expected, early in [(0, 250, 8), (1, 101, 0)]:
            # At exactly five seconds half of the 300 ms handoff is hidden.
            # Moving the request even 1 ms earlier loses eligibility.
            result = model.replay(data, [[(pre, 100)] * 8], 12, remove=1, hide=0.5)
            self.assertEqual((result.advance_ms, result.early_draws), (expected, early))

    def test_worker_absorbs_pre_request_saving(self):
        data = step(lead=-200)
        for row in data["221"]["ranks"]:
            row["wait"][0] = 100
            row["worker"]["create_msa_features"] = [100, 200]
        result = model.scenario(data, [[(40, 10)] * 8], 12, (0.5,) * 8, 1)
        self.assertEqual(result["baseline_advance_ms_per_update"], 50)
        self.assertEqual(result["baseline_early_draws"], 0)
        self.assertEqual(result["gc_effects"][1]["incremental_ms_per_update"], 10)

    def test_last_rank_switch_caps_saving(self):
        data = step()
        data["221"]["ranks"][4]["arrival"] = 760
        costs = [[(0, 0)] * 8]
        costs[0][4] = (0, 100)
        result = model.scenario(data, costs, 12, model.handoff.ZERO, 1)
        self.assertEqual(result["baseline_advance_ms_per_update"], 300)
        self.assertEqual(
            [
                (r["incremental_ms_per_update"], r["changed_last_rank_updates"])
                for r in result["gc_effects"]
            ],
            [(50, 0), (60, 1)],
        )

    def test_collection_spanning_wait_and_adam(self):
        data = step()
        rows = data["221"]["ranks"]
        for row in rows:
            row.update(dict.fromkeys(model.gc.PHASES, [0, 0]))
        rows[0].update(
            ema=[0, 600],
            wait=[600, 700],
            run_trunk=[700, 1300],
            arrival=1350,
            adam=[1400, 2000],
            end=2100,
            gc=[[0, 2000]],
        )
        *_, costs = model.gc.anomalies(data)
        self.assertEqual(costs[0][0], [600, 600])
        self.assertEqual(model.replay(data, costs, 8, remove=1).advance_ms, 650)

    def test_invalid_inputs(self):
        for costs in (
            [],
            [[(0, 0)] * 7],
            [[(1, 0)] * 8],
            [[(0, 401)] * 8],
            [[(float("nan"), 0)] * 8],
        ):
            with self.assertRaises(ValueError):
                model.replay(step(), costs, 8)
        with (
            patch.object(model.Path, "read_bytes", return_value=b"{}"),
            self.assertRaises(ValueError),
        ):
            model.load()

    def test_cli_errors_are_private(self):
        run = subprocess.run(
            [sys.executable, "-B", "-S", model.__file__, "missing-private-path"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, "")
        self.assertEqual(
            run.stderr.strip(), "Missing or inconsistent pinned GC and ZIP receipts"
        )


@unittest.skipUnless(
    all((model.handoff.EVIDENCE / name).is_file() for name in model.handoff.PINS),
    "Pinned evidence unavailable",
)
class ArchivedTests(unittest.TestCase):
    def test_pinned_receipts(self):
        result = json.loads(
            subprocess.check_output([sys.executable, "-B", "-S", model.__file__])
        )

        def numeric(x):
            if isinstance(x, dict):
                return all(map(numeric, x.values()))
            if isinstance(x, list):
                return all(map(numeric, x))
            return type(x) in (float, int)

        self.assertTrue(numeric(result))
        observed = result["observed_depth_8"]
        self.assertEqual(observed["matched_long_collections"], 88)
        self.assertEqual(observed["overlap_before_request_rank_ms"], 2091.372)
        self.assertEqual(observed["overlap_after_receipt_rank_ms"], 59652.007)
        rows = result["pre_decoder"] + result["projected_depth_12"]
        self.assertEqual(
            [r["baseline_advance_ms_per_update"] for r in rows],
            [0, 225.327, 387.537, 463.277, 528.21],
        )
        self.assertEqual(
            [r["incremental_handoff_ms_per_update"] for r in rows],
            [0, 0, 0, 75.739, 140.673],
        )
        self.assertEqual(
            [[e["incremental_ms_per_update"] for e in r["gc_effects"]] for r in rows],
            [
                [20.080, 34.898],
                [7.737, 11.768],
                [56.420, 90.297],
                [59.570, 95.748],
                [60.056, 97.252],
            ],
        )
        self.assertEqual(
            [r["gc_effects"][1]["changed_last_rank_updates"] for r in rows],
            [25, 27, 27, 30, 31],
        )
