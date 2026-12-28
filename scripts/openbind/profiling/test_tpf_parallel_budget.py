"""Check build charges and the transfer of a short replay's setup window."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.openbind.profiling import tpf_parallel_budget as budget


def sample(rank):
    phases = dict.fromkeys(budget.rank_clock.PHASES, 10**9)
    phases["prepare_epoch"] += rank * 10**9
    phases["teardown"] += (7 - rank) * 10**9
    details = dict(model=100, trainer=100, runner_setup=100)
    if not rank:
        details.update(write=100, commit=100)
    return dict(
        version=1,
        rank=rank,
        world=8,
        start=5,
        stop=10,
        elapsed_ns=sum(phases.values()),
        phases_ns=phases,
        details_ns=details,
    )


class ParallelBudget(unittest.TestCase):
    def test_setup_excludes_nested_and_later_work(self):
        ranks = [sample(i) for i in range(8)]
        self.assertEqual(budget.setup_seconds(ranks), (10, 17))
        for bad in (ranks[:7], ranks[::-1]):
            with self.assertRaises(ValueError):
                budget.setup_seconds(bad)
        ranks[4]["phases_ns"]["epoch"] += 1
        with self.assertRaises(ValueError):
            budget.setup_seconds(ranks)

    def test_charge_only_uncovered_time(self):
        # Trial costs 90 without its original build. 100 s meets the target.
        for overlap, cost in ((0, 120), (20, 100), (30, 90), (70, 90)):
            total, gain, margin = budget.project(101, 150, 60, 30, overlap)
            self.assertEqual(total, cost)
            self.assertAlmostEqual(gain, 101 / cost - 1)
            self.assertAlmostEqual(margin, 100 - cost)
        self.assertEqual(budget.project(101, 150, 60, 60, 0)[0], 150)

    def test_bad_costs(self):
        for elapsed, overlap in (
            (0, 0),
            (True, 0),
            (float("inf"), 1),
            (1, -1),
            (1, float("nan")),
        ):
            with self.assertRaises(ValueError):
                budget.project(101, 150, 60, elapsed, overlap)
        with self.assertRaises(ValueError):
            budget.project(101, 150, 150, 10, 0)

    def test_changed_replay(self):
        with TemporaryDirectory() as tmp:
            name = "rank-clock-9477.json"
            raw = (budget.clocks.clock.ROOT / name).read_bytes()
            (Path(tmp) / name).write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                budget.window(Path(tmp), 9477)

    def test_published_clocks_with_hypothetical_duration(self):
        report = budget.report(budget.clocks.clock.ROOT, 116.0)
        self.assertIn("95.43–95.47 s", report)
        self.assertIn("94.03–94.08 s", report)
        self.assertEqual(report.count("0.00 | 116.00 |"), 2)
        self.assertEqual(report.count("94.03 | 21.97 |"), 2)
        self.assertIn("+1.01% | +0.12 |", report)
        self.assertIn("+1.48% | +10.88 |", report)
        self.assertIn("22.09 s without overlap or 116.12 s", report)
        self.assertIn("| 9811 | 2162 | 97.10 |", report)
        self.assertIn("| 9837 |", report)
        self.assertTrue(report.endswith("\n"))

    def test_start_and_end_reconciliation(self):
        path = budget.setup.ROOT / "tpf-parallel-setup.json"
        first, *rest = json.loads(path.read_bytes())
        obs, clock = first["setup"], first["clock"]
        self.assertIs(budget.setup.verify(obs, clock), obs)
        for field in (
            "approx_before_updates_s",
            "approx_after_updates_s",
            "approx_finish_to_checkpoint_s",
            "bounds_per_rank",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                budget.setup.verify({**obs, field: obs[field] + 0.1}, clock)
        first["setup"]["max_sample_lag_s"] += 0.1
        with TemporaryDirectory() as tmp:
            (Path(tmp) / path.name).write_text(json.dumps([first, *rest]))
            with self.assertRaises(ValueError):
                budget.setup.table(Path(tmp))
