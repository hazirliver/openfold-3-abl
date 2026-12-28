"""Accounting checks use only synthetic Slurm rows and local receipts."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import scorecard_allocations as cost
from scripts.openbind.profiling.test_hopper_scorecard import (
    combined_timing,
    depth_receipts,
    required_timings,
    write,
)

PAIR = {k: ((11, 10), 8, 54.5) for k in (10, 11)}
ROWS = [
    f"{10 + i}|COMPLETED|0:0|2026-01-01T00:0{i}:00|"
    f"2026-01-01T00:0{i + 1}:00|60|1|gres/gpu=8,node=1"
    for i in range(2)
]


class Accounting(unittest.TestCase):
    def test_job_order_and_restricted_output(self):
        result = cost.extract(ROWS[::-1], PAIR)
        self.assertEqual(
            result,
            dict(version=1, jobs=[dict(job=i, elapsed_s=60, ranks=8) for i in PAIR]),
        )
        self.assertNotIn("2026", json.dumps(result))

    def test_bad_accounting(self):
        for old, new in (
            ("COMPLETED", "FAILED"),
            ("|0:0|", "|1:0|"),
            ("|60|", "|64|"),
            ("gpu=8", "gpu=4"),
            ("gpu=8", "gpu=4,gres/gpu=8"),
            ("node=1", "node=2"),
            ("T00:01:00|60|", "T00:01:01|61|"),
            ("T00:01:00|60|", "T00:00:50|50|"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                cost.extract([ROWS[0].replace(old, new), ROWS[1]], PAIR)
        for rows in (ROWS[:1], ROWS * 2, [*ROWS, ROWS[0].replace("10|", "12|")]):
            with self.assertRaises(ValueError):
                cost.extract(rows, PAIR)

    def test_matched_local_receipts(self):
        pairs = cost.expected()
        for job, (jobs, ranks, total) in pairs.items():
            self.assertIn(job, jobs)
            self.assertIn(ranks, (8, 16))
            self.assertGreater(total, 0)
        self.assertEqual(pairs[9518][0], (9518, 9519))
        self.assertEqual(pairs[9482][0], (9483, 9482))

    def test_depth_order_and_nodes(self):
        root = required_timings(Path(self.enterContext(tempfile.TemporaryDirectory())))
        initial = cost.expected(root)
        timing, _ = depth_receipts()
        path = root / "zip16-bounded-depth.json"
        write(path, timing)
        pairs = cost.expected(root)
        self.assertEqual(pairs.keys() - initial.keys(), {9632, 9634})
        write(root / "stack-loop-adds-768-pair.json", combined_timing())
        self.assertEqual(cost.expected(root).keys() - pairs.keys(), {9601, 9603})
        jobs = {j: pairs[j] for j in (9634, 9632)}
        for job, arm in ((9634, "depth12"), (9632, "depth16")):
            self.assertEqual(
                jobs[job], ((9634, 9632), 16, timing[arm]["all_updates_seconds"])
            )
        rows = [
            f"{job}|COMPLETED|0:0|2026-01-01T00:{start}|2026-01-01T00:{end}|"
            f"{elapsed}|2|gres/gpu=16,node=2"
            for job, start, end, elapsed in (
                (9634, "20:00", "40:00", 1200),
                (9632, "00:00", "19:40", 1180),
            )
        ]
        receipt = cost.extract(rows, jobs)
        write(root / cost.card.ALLOCATIONS, receipt)
        self.assertIn("1200 → 1180 s (+1.69%)", cost.card.report(root))
        for bad in (
            [rows[0].replace("gpu=16", "gpu=8"), rows[1]],
            [rows[0].replace("|2|", "|1|"), rows[1]],
            [rows[0].replace("9634", "9632"), rows[1].replace("9632", "9634")],
        ):
            with self.assertRaises(ValueError):
                cost.extract(bad, jobs)
        timing["depth16"]["depth"] = 12
        write(path, timing)
        with self.assertRaises(ValueError):
            cost.expected(root)
