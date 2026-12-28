"""Check exact handoff reconciliation, time accounting and ordered service."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import delivery_report as report


def example():
    state = dict(
        peak_kib=123,
        minor=2,
        major=1,
        involuntary=0,
        voluntary=0,
        cpu=10,
        affinity=8,
        shm_free=2048,
    )
    producers, consumers, draws = [], [], []
    # Batches 1 and 2 are initially queued. The first consumption opens slot 3.
    for number, start, sent, request in (
        (1, 10, 2, 23),
        (2, 21, 4, 28),
        (3, 32, 24, 40),
    ):
        ready = start + 12
        end = max(ready, request) + 3
        producers.append(
            dict(
                ordinal=number,
                start=start,
                sampled=start + 8,
                collate=start + 9,
                done=start + 10,
                cpu_ns=10,
                archive={"native_ns": 1},
                before=state,
                after=state,
                structure_ns=3,
                msa_ns=2,
                template_ns=1,
                loss_ns=1,
                gc_ns=0,
            )
        )
        consumers.append(
            dict(
                ordinal=number,
                submit=sent,
                submitted=sent + 1,
                ready=ready,
                request=request,
                received=end,
                cpu_unpinned=4,
                transfer=end + 1,
                transferred=end + 2,
                transfer_stream_ms=0.5,
            )
        )
        draws.append(
            dict(
                ordinal=number,
                wait_ns=end - request,
                ready_minus_request_ns=ready - request,
                cpu_unpinned=4,
            )
        )
    return producers, consumers, draws


class Delivery(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(report, STEPS=3, DEPTH=2))

    def test_handoff_attribution(self):
        rows = report.merge(*example())
        self.assertEqual([r["queue"] for r in rows], [1, 0, 0])
        self.assertEqual([r["lead_ns"] for r in rows], [1, -5, -4])
        self.assertEqual(
            rows[1]["late_ns"], dict(backlog=0, features=1, collation=2, handoff=2)
        )
        self.assertEqual(rows[0]["other_ns"], 1)
        self.assertEqual(report.describe(rows)["mean_transfer_stream_ms"], 0.5)

    def test_parallel_bound_preserves_initialization_and_order(self):
        p, c, _ = example()
        self.assertEqual(report.simulate(p, c, 1), [0, 5, 4])
        self.assertEqual(report.simulate(p, c, 2), [0, 0, 0])
        c[1]["request"] = 0
        self.assertEqual(report.simulate(p, c, 2)[1], 23)
        c[0]["ready"] += 4
        self.assertEqual(report.simulate(p, c, 2)[1], 26)

    def test_reject_wrong_rank_alignment_and_refill(self):
        for index, key in (
            (0, "ordinal"),
            (0, "sampled"),
            (1, "submit"),
            (1, "ready"),
            (2, "wait_ns"),
            (2, "ready_minus_request_ns"),
        ):
            with self.subTest(key=key):
                data = example()
                data[index][2][key] = 0
                with self.assertRaises(ValueError):
                    report.merge(*data)

    def test_sensor_deltas(self):
        p, c, d = example()
        p[1]["after"] = dict(p[1]["before"], minor=0)
        with self.assertRaises(ValueError):
            report.merge(p, c, d)
