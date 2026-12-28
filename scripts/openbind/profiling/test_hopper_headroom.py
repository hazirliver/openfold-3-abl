"""Checks for the offline Hopper review. Private SQLite files are optional."""

import unittest

from scripts.openbind.profiling import hopper_headroom as audit


class HopperHeadroom(unittest.TestCase):
    def test_reselect_late_rank(self):
        lens = [70, 100] + [30] * 6
        row = audit.barrier(lens, [70_000_000, 40_000_000] + [0] * 6, 100)
        self.assertEqual(row["partial_only_ceiling_ms"], 30)
        self.assertEqual(row["partial_100_ms"], 30)
        self.assertEqual(row["full_100_ms"], 0)
        self.assertFalse(row["full_length_last"])

    def test_ties_and_missing_full_length(self):
        row = audit.barrier([50] + [100] * 7, [0] * 8, 100)
        self.assertTrue(row["full_length_last"])
        self.assertEqual(row["partial_only_ceiling_ms"], 0)
        self.assertEqual(row["full_100_ms"], 0)
        with self.assertRaises(ValueError):
            audit.barrier([50] * 8, [0] * 8, 100)

    def test_groups_preserve_recycle_counts_and_window(self):
        heights = [[1, 3, 1], [3, 1, 3]]

        def mean_max(cycles, width):
            return audit.regroup_costs(heights, cycles, width, float)

        self.assertEqual(mean_max("010", 3), 3)
        self.assertEqual(mean_max("000", 1), 3)
        self.assertAlmostEqual(mean_max("001", 2), 7 / 3)

    def test_aggregate_by_duration(self):
        traces = [
            dict(
                counts=dict(grad=10, untagged_other_thread_in_backward=1),
                by_tag_ms=dict(grad=4, untagged_other_thread_in_backward=3),
            ),
            dict(
                counts=dict(untagged_other=1, untagged_other_thread_in_backward=1),
                by_tag_ms=dict(untagged_other=2, untagged_other_thread_in_backward=1),
            ),
        ]
        summary = audit.coverage(traces)
        self.assertEqual(summary["counts"]["total"], 13)
        self.assertEqual(summary["by_tag_ms"]["untagged_pct"], 60)
        self.assertAlmostEqual(summary["by_tag_ms"]["pct_of_untagged"], 400 / 6)

    def test_archive(self):
        pairs = audit.comparisons()
        self.assertEqual(audit.summarize(pairs)["faster_lower_active"], 22)
        profiles = {p["job"]: p for p in audit.windows()}
        self.assertEqual(profiles[9595]["full_length_last"], 103)
        self.assertEqual(profiles[10007]["full_length_last"], 23)
        self.assertAlmostEqual(profiles[10007]["partial_only_ceiling_ms"], 17.443697, 5)
        self.assertEqual(profiles[10007]["omit_largest_ceiling_ms"], 0)
        costs = audit.scheduling()["mean_max_size_component_ms"]
        self.assertAlmostEqual(costs[1] - costs[32], 115.372, 3)
