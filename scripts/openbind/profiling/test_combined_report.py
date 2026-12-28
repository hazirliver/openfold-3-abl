"""Check rank denominators, clip masks and nonadditive timeline spans."""

import unittest
from copy import deepcopy

from scripts.openbind.profiling import combined_report as report


def clock(rank):
    rows = []
    spans = []
    for i, step in enumerate(report.STEPS):
        begin = 10_000_000 * i + rank * 100_000
        rows.append(
            dict(
                step=step,
                end=begin + 9_000_000,
                allocated=1,
                peak=2,
                reserved=3,
                retries=0,
            )
        )
        for j, label in enumerate(
            (
                "ema",
                "loss",
                "backward",
                "clip_and_accumulate",
                report.BOUNDARY,
                "adam",
                "metrics",
            )
        ):
            if step == 201 and label == "ema":
                continue
            t = begin + j * 1_000_000
            spans.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[t, t + 500_000],
                    thread_ns=300_000,
                    cuda_ms=[t / 1e6, t / 1e6 + 0.2],
                    streams=[1, 1],
                )
            )
    return dict(
        version=1,
        rank=rank,
        start=[0, 0],
        end=[2_000_000_000] * 2,
        elapsed_ms=2000.0,
        memory=rows,
        gc=[],
        spans=spans,
        checkpoints=7,
        capture=[232, 234],
    )


class Report(unittest.TestCase):
    def test_half_open_board_window(self):
        rows = [
            dict(t=t, watts=w, gpu=g, limit_w=700)
            for t, w, g in (
                (19, 700, 100),
                (20, 700, 100),
                (33, 630, 97),
                (100, 300, 100),
                (200, 700, 100),
            )
        ]
        data = dict(samples=rows, bounds=list(enumerate(range(201), 200)))
        self.assertEqual(
            report.samples(data),
            dict(total=3, active_100=2, watts_630=2, both=1, watts_700=1, both_700=1),
        )
        rows[1]["limit_w"] = 600
        with self.assertRaises(ValueError):
            report.samples(data)

    def test_alignment(self):
        ranks = [report.clocks(clock(i), i) for i in range(8)]
        summary = report.alignment(ranks)
        self.assertEqual(len(summary), 200)
        self.assertEqual(summary[0]["last_rank"], 7)
        self.assertEqual(summary[0]["spread_ms"], 0.7)
        self.assertEqual(summary[-1]["sync_tail_ms"], 0.5)
        self.assertEqual(summary[-1]["finish_tail_ms"], 5)
        self.assertNotIn("previous_ema", ranks[0]["rows"][0]["phases"])
        self.assertIn("previous_ema", ranks[0]["rows"][1]["phases"])
        self.assertNotIn("arrival", ranks[2]["rows"][0])
        self.assertEqual(ranks[5]["rows"][1]["arrival_relative_ms"], -0.2)

    def test_missing_or_cross_stream_phase(self):
        trace = clock(0)
        trace["spans"][4]["streams"] = [1, 2]
        with self.assertRaises(ValueError):
            report.clocks(trace, 0)
        trace["spans"].pop(4)
        with self.assertRaises(ValueError):
            report.clocks(trace, 0)

    def test_slowest_cumulative_rank_and_real_clip_positions(self):
        rows = [
            dict(
                step=s,
                tokens=5,
                recycles=1,
                norm=0.2,
                lead_ns=10,
                wait_ns=12,
                seconds=1,
                peak=123,
            )
            for s in report.STEPS
        ]
        original = dict(job=12222, ranks=[deepcopy(rows) for _ in range(8)])
        tiles = deepcopy(original)
        tiles["job"] = 12221
        for i in (1, 5):
            original["ranks"][i][30 + i]["seconds"] += 1
        original["ranks"][3][105]["norm"] = 11
        tiles["ranks"][3][105]["norm"] = 10
        pair = {
            k: dict(
                job=arm["job"],
                timed_valid_tokens=7200,
                preclip=dict(above_threshold=int(k == "original")),
            )
            for k, arm in zip(report.ROLES, (original, tiles), strict=True)
        }
        result = report.analyze([original, tiles], pair)
        self.assertEqual(result["original"]["seconds"], 181)
        self.assertEqual(result["clip_mismatches"], [[306, 3]])
        self.assertEqual(result["faster_blocks"], 2)
        tiles["ranks"][1][100]["recycles"] = 2
        with self.assertRaises(ValueError):
            report.analyze([original, tiles], pair)
