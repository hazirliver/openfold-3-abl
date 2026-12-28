"""CPU checks of the 384-token projection and narrow reader."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_index_budget as index
from scripts.openbind.profiling import zip_phase_report as report
from scripts.openbind.profiling import zip_phase_size as phase
from scripts.openbind.profiling.phase_followup import numeric
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_phase_clock import example


class IndexBudgetTest(unittest.TestCase):
    def test_last_rank_and_queue_match_size_model(self):
        # Both models save 9 and 1 ms. The second rank becomes last.
        rows = [
            [
                [100_000_000, 18_000_000, -10_000_000],
                [97_000_000, 2_000_000, -1_000_000],
            ]
        ] * 2
        old = [[[384, t, p, 0, offset] for t, p, offset in b] for b in rows]
        expected = phase.project(old, [[4401, 1467]] * 2, dict(normalized_ms=9.0))
        result = [index.project(rows, 50, t) for t in phase.TAU]
        self.assertEqual(result, expected["queue"])
        self.assertEqual([q["changed"] for q in result], [2, 2, 2])
        self.assertEqual([q["ms_per_update"] for q in result], [2.5, 3.5, 4.0])

    def test_late_delivery_and_threshold_ceiling(self):
        # Saving 100 ms in step one gets erased by a late second delivery.
        rows = [[[300_000_000, 100_000_000, -1]], [[200_000_000, 100_000_000, 1]]]
        self.assertEqual(index.threshold(rows, 50, 0), 100)
        self.assertIsNone(index.threshold(rows, 50.01, 0))
        self.assertEqual(index.threshold(rows, 50.01, 1), 50.1)
        self.assertEqual(index.threshold(rows, 0, 0.5), 0)

    def test_narrow_reader_and_join(self):
        compile(index.emit(), "<reader>", "exec")
        post = dict(mean_ms=35, removed_ms=35, half_cost_ms=17.5)
        proof = dict(candidate=dict(sync=dict(phases=dict(post_rollout=post))))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            for rank in phase.RANKS:
                path = root / f"rank-{rank}/receiver.json"
                path.parent.mkdir()
                receipt = record(rank, 200)
                for draw in receipt["deliveries"]["draws"]:
                    draw["ready_minus_request_ns"] = -draw["ordinal"]
                path.write_text(json.dumps(receipt))
            with (
                patch.object(report, "extract", return_value=proof),
                patch.object(report, "canonical", phase.canonical, create=True),
                patch.object(
                    report.graph_depth, "receipt_paths", return_value=(root, root)
                ),
                patch.object(
                    report.clock,
                    "check",
                    return_value=[example(r) for r in phase.RANKS],
                ),
            ):
                raw = index.collect(report, root, phase.JOBS)
                with self.assertRaises(ValueError):
                    index.collect(report, root, phase.JOBS[::-1])
        self.assertTrue(numeric(raw))
        rows = raw["rows"]
        self.assertEqual(rows[0][2], [860000002, 35000000, -21])
        self.assertEqual(rows[-1][7], [960000007, 35000000, -200])
        reference = [[[384, t, 1, 1, d] for t, _, d in b] for b in rows[:109]]
        self.assertEqual(index.validate(raw, proof, reference), rows)
        for step, column, value in (
            (0, 2, -22),
            (108, 0, 2**29),
            (109, 1, 1),
            (179, 2, True),
        ):
            bad = copy.deepcopy(raw)
            bad["rows"][step][0][column] = value
            with self.subTest(step=step), self.assertRaises(ValueError):
                index.validate(bad, proof, reference)

    def test_archive_when_available(self):
        path = phase.ROOT / "hopper-20261225" / "zip-index-384-window.json"
        if not path.is_file():
            self.skipTest("Full 384 window unavailable")
        raw = phase.load(path)
        data = index.analyze(raw)
        short, full = data["windows"]
        self.assertEqual(short["both_pct"], [55.2, 49.7, 33.9])
        self.assertEqual(full["both_pct"], [None, None, 33.0])
        self.assertEqual(full["steady_pct"], [None, 49.5, 22.3])
        self.assertAlmostEqual(
            full["cuts"][2]["queue"][2]["ms_per_update"], 86.1743108667
        )
        text = index.report(data)
        for value in ("1.28%", "0.72%", "2.34%", "1.74%", "57.04 ms", "unreachable"):
            self.assertIn(value, text)
        raw["rows"][-1][1][2] -= 1
        with self.assertRaises(ValueError):
            index.analyze(raw)
