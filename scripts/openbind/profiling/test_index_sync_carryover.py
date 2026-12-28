"""Exercise rank alignment and the archived two-boundary timing model."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import index_sync_carryover as study

MS = study.MS


class Carryover(unittest.TestCase):
    def test_hidden_delay_and_reselection(self):
        exits = [10 * MS, 2 * MS] + [MS] * 6
        offsets = [-4 * MS, 0] + [-10 * MS] * 6
        self.assertEqual(study.advance(exits, offsets, 2 * MS), 0)
        self.assertEqual(study.advance(exits, offsets, MS), 1)
        # Rank 0 now arrives last, but rank 1 is only 2 ms ahead.
        offsets[:2] = [0, -2 * MS]
        self.assertEqual(study.advance(exits, offsets, 2 * MS), 2)
        self.assertEqual(study.advance(exits[::-1], offsets[::-1], MS), 3)
        offsets[1] = 0
        self.assertEqual(study.advance(exits, offsets, 2 * MS), 0)

    def test_common_time_invariant(self):
        for shift in (0, 10**12):
            exits = [shift + 11] + [shift + 10] * 7
            offsets = [0] + [-MS] * 7
            self.assertEqual(study.advance(exits, offsets, shift + 10.5), 0.5 / MS)
            self.assertEqual(study.advance(exits, offsets, shift + 11), 0)

    def test_invalid_intervals(self):
        exits, offsets = [MS] * 8, [0] * 8
        for x, y, cap in (
            (exits[:-1], offsets, MS),
            (exits, offsets[:-1], MS),
            ([0] + exits[1:], offsets, MS),
            (exits, [False] + offsets[1:], MS),
            (exits, [-1] * 8, MS),
            (exits, [1] + offsets[1:], MS),
            (exits, offsets, MS - 1),
            (exits, offsets, float("nan")),
        ):
            with self.subTest(x=x, y=y, cap=cap), self.assertRaises(ValueError):
                study.advance(x, y, cap)

    def test_pinned_partitions(self):
        read = study.budget.card.read
        for job, name in study.FILES.items():
            # Swapping work on two ranks retains every overall time sum.
            def changed(path, target=name):
                data = read(path)
                if path.name == target:
                    times = data.get("partition", data)["steps"][0]["backward_ns"]
                    times[0], times[1] = times[1], times[0]
                return data

            with (
                self.subTest(job=job),
                patch.object(study.budget.card, "read", changed),
                self.assertRaises(ValueError),
            ):
                study.transitions(job)

    def test_source_pin(self):
        read = study.budget.card.read

        def changed(path):
            data = read(path)
            if path.name == study.budget.SOURCES[9723][1]:
                data["max_abs_drift_ms"] *= 0.99
            return data

        with (
            patch.object(study.budget.card, "read", changed),
            self.assertRaises(ValueError),
        ):
            study.transitions(9723)

    def test_archived_transitions(self):
        for job in study.FILES:
            rows = study.transitions(job)
            self.assertEqual([r["step"] for r in rows], list(range(221, 244)))
            for r in rows:
                self.assertTrue(0 <= r["last"] <= r["median"] <= r["first"])
                self.assertLessEqual(r["first"], r["spread"])
        event = study.transitions(10007)[19]
        self.assertEqual(
            (event["rank"], event["next_entry"], event["next_exit"]), (3, 7, 0)
        )
        self.assertEqual(event["gap"], 737.966399)
        self.assertEqual(event["early"], 823.72143)
        self.assertEqual(event["last"], 0)
        self.assertEqual(event["first"], 3.235467)

    def test_omission_report(self):
        text = study.report()
        for row in (
            "9718 | 23 | 2.01 | 3.10 | 6.56",
            "9723 | 23 | 0.32 | 1.48 | 4.46",
            "10007 | 23 | 0.61 | 2.01 | 5.26",
            "10007 sensitivity | 22 | 0.64 | 2.10 | 5.36",
            "45.63 | 5/23 | 4/23",
        ):
            self.assertIn(row, text)


if __name__ == "__main__":
    unittest.main()
