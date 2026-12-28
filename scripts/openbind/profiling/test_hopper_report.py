"""Check the denominators, window boundaries and replay accounting."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_report as report


class TestHopperReport(unittest.TestCase):
    def test_bursts_and_sustained_power(self):
        def board(rank, limit, fraction):
            return dict(
                rank=rank,
                node=0,
                local=rank,
                bounds=[[200 + i, i] for i in range(201)],
                samples=[
                    dict(
                        t=t,
                        gpu=100,
                        watts=limit if t in (20, 200) else 10,
                        mj=t * limit * 1000 * fraction,
                        limit_w=limit,
                        reasons=0,
                        temp=50,
                        memory=70,
                        used_gib=30,
                        sm_mhz=1900,
                        mem_mhz=2200,
                        ticks=t * 10,
                        idle=t,
                        read=t,
                        write=t,
                        ram_gib=100,
                    )
                    for t in range(0, 203, 2)
                ],
            )

        a, b = board(0, 700, 0.9), board(1, 500, 0.5)
        for sample in b["samples"]:
            sample["gpu"] = 99
        result = report.counter_windows([a, b], 2)
        self.assertEqual(
            result,
            dict(
                mean_w=440,
                median_spacing=2,
                min_hit=0,
                max_hit=1 / 90,
                intervals=178,
                intervals_near=89,
                updates=360,
                updates_near=180,
                max_update=0.9,
            ),
        )
        with self.assertRaises(ValueError):
            report.counter_windows([b, a], 2)
        b["samples"][12]["mj"] = 1
        with self.assertRaises(ValueError):
            report.counter_windows([a, b], 2)
        del a["samples"][21]["limit_w"]
        self.assertIsNone(report.counter_windows([a], 1))

    def test_timed_samples(self):
        rows = [{"t": t} for t in (10, 19.9, 20, 39, 40, 41)]
        record = dict(bounds=[[220, 20], [400, 40]], samples=rows)
        self.assertEqual(report.timed_samples(record), rows[2:4])

    def test_power_bands_conditioned_on_full_activity(self):
        samples = [
            {"gpu": gpu, "watts": watts}
            for gpu, watts in ((90, 600), (100, 150), (100, 200), (100, 500), (99, 50))
        ]
        self.assertEqual(
            report.distribution(samples),
            dict(samples=5, p95=580, peak=600, full=3, low=1, high=1),
        )
        self.assertEqual(report.share(1, 3), "33.3%")
        self.assertEqual(report.share(0, 0), "—")

    def test_power_limits(self):
        samples = [
            dict(gpu=100, watts=630, limit_w=700),
            dict(gpu=64, watts=400, limit_w=400),
            dict(gpu=100, watts=100, limit_w=500),
        ]
        p = report.distribution(samples)["power"]
        self.assertEqual((p["min_limit"], p["max_limit"]), (400, 700))
        self.assertAlmostEqual(p["mean_fraction"], 0.7)
        self.assertAlmostEqual(p["p95_fraction"], 0.99)
        self.assertEqual(p["near_limit"], 2)
        self.assertEqual(p["full_near_limit"], 1)
        for invalid in (0, -1, float("nan"), None):
            samples[1]["limit_w"] = invalid
            with self.assertRaises(ValueError):
                report.distribution(samples)
        del samples[1]["limit_w"]
        with self.assertRaises(ValueError):
            report.distribution(samples)

    def test_trace_uses_total_wall_time_and_keeps_overlap(self):
        trace = dict(
            rank=8,
            warnings=[],
            requested_steps=[233, 237],
            coverage={"attributed_records": 1},
            kernels={"k": dict(ms=1, calls=1)},
            windows={
                str(i): dict(
                    wall_ms=wall,
                    gpu_busy_ms=7,
                    no_recorded_activity_ms=wall - 7,
                    nccl_without_other_activity_ms=1,
                    activity={"nccl": {"busy_ms": 3}},
                    host={"wait": {"without_recorded_gpu_ms": 2}},
                )
                for i, wall in enumerate((10, 10, 10, 10, 60), 233)
            },
        )
        self.assertEqual(
            report.trace_row(trace, 8), "8 | 20 | 13 | 2 | 1 | 35.0% | 30.0%"
        )
        trace["windows"]["233"]["host"]["wait"]["without_recorded_gpu_ms"] = 4
        with self.assertRaisesRegex(ValueError, "Input gap"):
            report.trace_row(trace, 8)

    def test_changed_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(observe=True)
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "comparison.json").write_text(
                json.dumps(dict(plan=plan, observation_sha256={}))
            )
            (root / "observations").mkdir()
            (root / "observations/gpu-00000.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed observation files"):
                report.read_suite(root)
