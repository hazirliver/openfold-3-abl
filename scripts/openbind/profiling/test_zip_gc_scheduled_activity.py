"""Synthetic two-arm collection summaries. No trainer, devices or jobs."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import trainer_gc, zip_gc_schedule
from scripts.openbind.profiling import zip_gc_activity as reader
from scripts.openbind.profiling.test_zip_gc_schedule import example


def arm(scheduled):
    receipts, windows, counts = [], [], []
    for rank in reader.RANKS:
        receipt, trace = example(rank, scheduled)
        calls = receipt["calls"]
        # Make warmup, first terminal and residual costs distinguishable.
        calls[0]["start"] -= 50 * reader.MS
        calls[-2]["start"] -= reader.MS
        calls[-1]["end"] += 5 * reader.MS
        calls[-1]["collected"] = trace["gc"]["events"][-1]["collected"] = rank
        for i, s in enumerate(receipt["samples"]):
            s["anon_kib"] -= 2 * s["step"]
            s["pressure"] += i
            if i == 5:
                s["headroom_bytes"] -= rank
            if not rank:
                s.update(headroom_bytes=None, pressure=None, oom=None)
            if rank == 7 and i == 10:
                s["rss_kib"] += 1632
        zip_gc_schedule.validate(receipt, rank, scheduled, trace)
        rows, totals = reader.project(trace)
        rows[221].late = rank == 5
        receipts.append(receipt)
        windows.append(rows)
        counts.append(totals)
    return receipts, windows, counts


class ScheduledActivityTest(unittest.TestCase):
    def test_terminal_split_and_timed_totals(self):
        for scheduled, n in ((False, 2), (True, 16)):
            receipts, _, counts = arm(scheduled)
            stats = reader.schedule_stats(receipts, counts, scheduled)
            self.assertEqual(len(stats["ranks"]), 8)
            self.assertEqual(stats["timed_explicit_count"], 8 * n)
            self.assertEqual(stats["timed_explicit_ms"], 8 * (302 * n + 6))
            self.assertEqual(stats["explicit_callback_ms"], 8 * 300 * n)
            self.assertEqual(stats["terminal_ms"], 8 * 303)
            self.assertEqual(stats["residual_ms"], 8 * 307)
            self.assertEqual(stats["timed_explicit_collected"], 8 * (n - 1) * 2 + 28)
            self.assertEqual(stats["residual_collected"], 28)
            self.assertEqual(stats["other_gen2_count"], 8)
            self.assertEqual(stats["other_gen2_ms"], 4800)
            for rank, row in enumerate(stats["ranks"]):
                self.assertEqual(row["rank"], rank)
                self.assertEqual(row["timed_explicit_count"], n)
                self.assertEqual(row["intermediate_ms"], 302 * (n - 2))
                self.assertEqual(row["terminal_collected"], 2)
                self.assertEqual(row["residual_collected"], rank)
                self.assertEqual(
                    row["explicit_callback_ms"] + row["other_gen2_ms"],
                    counts[rank]["timed_wall"] / reader.MS,
                )

    def test_sampled_memory_and_shared_counters(self):
        receipts, _, counts = arm(True)
        stats = reader.schedule_stats(receipts, counts, True)
        self.assertEqual(stats["samples_per_rank"], 16)
        self.assertEqual(stats["headroom_ranks"], 7)
        self.assertEqual(stats["pressure_ranks"], 7)
        self.assertEqual(stats["min_headroom_bytes"], 64 * 2**30 - 7)
        self.assertEqual(stats["max_pressure_delta"], 15)
        self.assertIsNone(stats["ranks"][0]["pressure_delta"])
        self.assertIsNone(stats["ranks"][0]["min_headroom_bytes"])
        last = stats["ranks"][-1]
        self.assertEqual(last["anon_kib"]["slope_per_update"], -2)
        self.assertEqual(last["anon_kib"]["delta"], -360)
        self.assertEqual(
            last["rss_kib"],
            dict(
                start=4 * 2**20 + 220,
                peak=4 * 2**20 + 340 + 1632,
                end=4 * 2**20 + 400,
                delta=180,
                slope_per_update=2,
            ),
        )
        for receipt in receipts:
            for s in receipt["samples"]:
                s.update(headroom_bytes=None, pressure=None, oom=None)
        missing = reader.schedule_stats(receipts, counts, True)
        self.assertIsNone(missing["max_pressure_delta"])
        self.assertIsNone(missing["min_headroom_bytes"])
        self.assertEqual(missing["headroom_ranks"], 0)
        self.assertEqual(missing["pressure_ranks"], 0)

    def test_reconciliation_rejects_wrong_arms_and_different_event_totals(self):
        receipts, _, counts = arm(False)
        for rows, totals, scheduled in (
            (receipts, counts, True),
            (receipts[::-1], counts, False),
            (receipts[:-1], counts, False),
            (receipts, counts[1:], False),
        ):
            with self.assertRaises(ValueError):
                reader.schedule_stats(rows, totals, scheduled)
        for key in ("timed_wall", "touching_events", "after_sync"):
            altered = [dict(counts[0]) | {key: 0}, *counts[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.schedule_stats(receipts, altered, False)

    def test_active_pair_only_and_background_groups(self):
        records = [arm(False), arm(True)]
        root = Path("private")
        for active in (False, True):
            names = ("control", "scheduled") if active else ("sync", "receive")
            plan = dict(
                gc_rank_sha256="a" * 64,
                trainer_gc_sha256=reader.zip_receive.rerun.sha(
                    Path(trainer_gc.__file__)
                ),
            )
            if active:
                plan["gc_schedule_sha256"] = "b" * 64
            pair = {name: dict(timed_seconds=720 + i) for i, name in enumerate(names)}
            calls = [
                (windows[rank], counts[rank], (2000, 10, 10))
                for _, windows, counts in records
                for rank in reader.RANKS
            ]
            with (
                patch.object(reader, "read", return_value=plan),
                patch.object(reader.zip_receive, "extract", return_value=pair),
                patch.object(reader.compare_runs, "attempt", return_value=root),
                patch.object(reader.compare_runs, "run_path", return_value=root),
                patch.object(reader, "rank_windows", side_effect=calls) as projected,
                patch.object(
                    reader.zip_receive,
                    "schedule_receipts",
                    side_effect=[r[0] for r in records],
                ) as schedule,
            ):
                result = reader.extract(root, (1, 2))
            self.assertNotIn("private", json.dumps(result, allow_nan=False))
            self.assertEqual(schedule.call_count, 2 if active else 0)
            self.assertEqual(
                [c.args[-1] for c in projected.call_args_list],
                [active] * 8 + [True] * 8,
            )
            if active:
                self.assertEqual(result["pair"], pair)
            else:
                self.assertNotIn("pair", result)
            for i, name in enumerate(names):
                stats = result[name]
                self.assertEqual("schedule" in stats, active)
                if active or i:
                    self.assertEqual(stats["groups"]["late"]["updates"], 1)
                    self.assertEqual(stats["groups"]["ready"]["updates"], 179)
                else:
                    self.assertNotIn("late", stats["groups"])


if __name__ == "__main__":
    unittest.main()
