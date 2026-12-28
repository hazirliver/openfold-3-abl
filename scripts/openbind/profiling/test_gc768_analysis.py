"""Check calibration, last-rank changes and idle overlap without CUDA."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import gc768_probe as probe
from scripts.openbind.profiling.test_aux_queue_clock import example
from scripts.openbind.profiling.test_gc768_probe import payload
from scripts.openbind.profiling.test_phase_clock import BASE
from scripts.openbind.profiling.test_phase_energy import observer

MS = probe.MS


def data(*, active=100, clear=False):
    boards = [observer(i) for i in range(8)]
    payloads = [payload(i) for i in range(8)]
    for record, gpu in zip(payloads, boards, strict=True):
        if clear:
            record["events"] = record["events"][:1]
            record["count"] = 1
        for sample in gpu["samples"]:
            sample["gpu"] = active
    timing = probe.collect([example(i) for i in range(8)], boards, payloads)
    return dict(job=100, **probe.FIXED, **timing)


class Exposure(unittest.TestCase):
    def test_migration(self):
        evidence = data(active=50)
        row = evidence["steps"][1]["ranks"]
        # Rank 7 arrived last on the host. Rank 6 started 16 ms earlier,
        # with its own 10 ms collection. Rank 6 was last on the GPU.
        self.assertEqual(probe.savings(row, 0, 2), 26)
        self.assertEqual(probe.savings(row, 0, 2, 0.5), 21)
        self.assertEqual(probe.savings(row, 1, 3), 10)
        self.assertEqual(probe.savings(row, 1, 4), 5)
        self.assertEqual(row[7][3], 179 * MS)
        self.assertEqual(row[7][4:7], [89_500_000] * 3)
        text = probe.report(evidence, allow_dry=True)
        self.assertIn("50.0% activity and 500 W", text)
        self.assertIn("105.0 ms, clipped", text)
        self.assertIn("| Pre-sync collection | Host | 0.9 | 1.1 | 0/24 | 0.0 |", text)
        self.assertIn("**5.4 ms**", text)
        self.assertIn("**2.7 ms**", text)
        self.assertIn("| 222 | 2 | 0 | 7 | 6 | 26.0 | 10.0 | 5.0 |", text)
        self.assertNotIn(str(BASE), text)

    def test_no_events(self):
        empty = data(clear=True)
        self.assertEqual(probe.validate(empty, 100, allow_dry=True), empty)
        self.assertNotIn("on the counters", probe.report(empty, allow_dry=True))
        self.assertEqual(sum(r["ns"] for r in empty["ranks"]), 0)

    def test_tail_is_not_barrier_exposure(self):
        rec = payload(7)
        event = rec["events"][1]
        event.update(step=244, start=BASE + 23940 * MS, end=BASE + 24000 * MS)
        rows, totals = probe._rank(example(7), observer(7), rec, 7)
        self.assertEqual(totals["tail_ns"], 60 * MS)
        self.assertEqual(totals["ns"], 60 * MS)
        self.assertTrue(all(sum(row[2:]) == 0 for row in rows))

    def test_reject_bad_alignment_and_totals(self):
        record = payload(7)
        with patch.dict(record, end=BASE), self.assertRaises(ValueError):
            probe._rank(example(7), observer(7), record, 7)
        with self.assertRaises(ValueError):
            probe._rank(example(7), observer(6), record, 7)
        evidence = data()
        for field, value in (
            ("ns", 1),
            ("tail_ns", 1),
            ("idle_ns", -1),
            ("cadence_ns", 0),
            ("clock_bound_ns", 120 * MS),
            ("mj", float("nan")),
            ("origins", {"address": 1}),
            ("timed_counts", [0, 0, True]),
        ):
            with (
                self.subTest(field=field),
                patch.dict(evidence["ranks"][7], {field: value}),
                self.assertRaises(ValueError),
            ):
                probe.validate(evidence, 100, allow_dry=True)
        cell = evidence["steps"][1]["ranks"][7]
        cell[4] = cell[2]
        with self.assertRaises(ValueError):
            probe.validate(evidence, 100, allow_dry=True)

    def test_shift_has_expected_direction(self):
        gpu = observer(7)
        for sample in gpu["samples"]:
            sample["gpu"] = 0 if sample["t"] < BASE / 1e9 + 1.05 else 100
        rows, counts = probe._rank(example(7), gpu, payload(7), 7)
        self.assertTrue(0 < counts["idle_ns"] < counts["ns"])
        self.assertLess(rows[1][6], rows[1][4])
        self.assertGreater(rows[1][5], rows[1][4])
