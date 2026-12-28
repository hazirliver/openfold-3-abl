"""Test the shape diagnostic against the single-arm plan and clock guards."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import (
    allrank_report,
    allrank_stage,
    combined_report,
    integrated_profile,
    timeline_report,
)
from scripts.openbind.profiling.test_combined_report import clock


class AllRank(unittest.TestCase):
    def test_scheduler_counts_and_shared_window(self):
        timelines = []
        for rank in range(8):
            raw = clock(rank)
            for span in raw["spans"]:
                span.update(runnable_ns=11_000, slices=2)
            observed = combined_report.clocks(raw, rank)
            del raw["spans"][0]["runnable_ns"]
            with self.assertRaises(ValueError):
                combined_report.clocks(raw, rank)
            for row in observed["rows"]:
                for name, count in (
                    ("flat_sync", 1),
                    ("flat_sum", 2),
                    ("flat_normalize", 1),
                ):
                    row["phases"][name] = [count, 2, 1, 1]
                    row["scheduler"][name] = [
                        100 if row["step"] in (201, 302, 309) else 1,
                        2,
                    ]
            timelines.append(observed)
        arm = dict(
            job=1, timelines=timelines, arrivals=combined_report.alignment(timelines)
        )
        result = allrank_report.scheduler_summary(arm)
        self.assertAlmostEqual(result["loss"]["mean_runnable_ms"], 0.011)
        self.assertEqual(result["flat_sum"]["mean_runnable_ms"], 1)
        self.assertEqual(timeline_report.clock_summary(arm, shaped=True)["steps"], 172)
        timelines[0]["rows"][32]["phases"]["flat_sum"][0] = 1
        with self.assertRaises(ValueError):
            allrank_report.scheduler_summary(arm)

    def test_integrated_observer(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "observer.py"
            integrated_profile.observer(source)
            namespace = {}
            exec(compile(source.read_text(), str(source), "exec"), namespace)
            observer = namespace["Timeline"](0, None)
            self.assertEqual(list(namespace["SHAPES"]), [304, 305, 306, 307])
            self.assertEqual(
                integrated_profile.rerun.sha(source), integrated_profile.TIMELINE
            )
            observer.step = 401
            observer.anchor = SimpleNamespace(elapsed_time=lambda event: event)
            observer.start = (0, 1)
            events = [(1, 2, 0.1, 0), (11, 6, 0.2, 0)]
            with (
                patch.object(observer, "event", side_effect=events),
                patch.dict(namespace, scheduler=iter([(12, 3), (16, 4)]).__next__),
                patch.object(observer, "calibrate", return_value=((11, 13), 0.3)),
            ):
                with observer.span("flat_sync"):
                    pass
                result = observer.finish()["spans"][0]
                self.assertEqual(result["thread_ns"], 4)
                self.assertEqual(result["runnable_ns"], 4)
                self.assertEqual(result["slices"], 1)
                observer.pending[0][4] = (8, 2)
                with self.assertRaises(ValueError):
                    observer.finish()

    def test_preserve_all_large_gaps(self):
        # Thirteen gaps exercise the separate list beyond the top twelve.
        offsets = dict(
            host={"adam": [[0, 750]], "_sync_and_average_grads": [[850, 890]]},
            gc=[[2, 700, 800]],
            until_callback=1600,
        )
        arm = {
            "timelines": [
                {
                    "rows": [
                        dict(
                            step=i,
                            capture_offsets_ms=offsets,
                            arrival_relative_ms=-30 * rank,
                        )
                        for i in (201, 202, 203)
                    ]
                }
                for rank in range(8)
            ]
        }
        trace = dict(
            rank=0,
            first=201,
            step_ns=[{"idle": 1_150_000_000}, {"idle": 400_000_000}],
            gaps_at_least_100ms=[
                [
                    100_000_000,
                    i * 100_000_000,
                    "kernel",
                    "gemm",
                    "adam",
                    "api_entered_in_gap",
                    "launch",
                    90_000_000,
                    "adam",
                ]
                for i in range(1, 14)
            ],
        )
        result = sorted(
            timeline_report.large_gaps([trace], arm),
            key=lambda x: (x["step"], x["end_ms"]),
        )
        self.assertEqual(len(result), 13)
        self.assertEqual(result[7]["gen2_ms"], 100)
        self.assertEqual(result[7]["host_ms"], {"adam": 50})
        self.assertEqual(result[7]["isolated_advance_ms"], 30)
        self.assertEqual(result[8]["before_sync_ms"], 50)
        self.assertEqual(result[8]["in_sync_ms"], 40)
        self.assertEqual(result[8]["after_return_ms"], 10)
        self.assertEqual(result[8]["next_advance_ms"], 10)
        self.assertEqual(result[9]["isolated_advance_ms"], 0)
        self.assertEqual(result[9]["next_advance_ms"], 30)
        self.assertTrue(result[11]["crosses_ema"])
        self.assertEqual(result[11]["step"], 202)
        self.assertEqual(result[11]["host_ms"], {"adam": 50})
        self.assertEqual(
            timeline_report.gap_step(trace, 1_150_000_000), (202, 1_150_000_000)
        )
        with self.assertRaises(ValueError):
            timeline_report.gap_step(trace, 1_550_000_000)
        earlier = timeline_report.large_gaps([dict(trace, rank=3)], arm)
        self.assertTrue(all(x["isolated_advance_ms"] == 0 for x in earlier))
        self.assertTrue(all(x["next_advance_ms"] == 0 for x in earlier))
        trace["gaps_at_least_100ms"][0][0] -= 1
        with self.assertRaises(ValueError):
            timeline_report.large_gaps([trace], arm)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = allrank_stage.stage(Path(tmp).resolve() / "snapshot")
            _, _, pins = allrank_stage.rehearsal(folder, "worker-0")
            self.assertEqual(
                pins,
                (allrank_stage.PLAN, allrank_stage.HELPERS, allrank_stage.TIMELINE),
            )
            code = (folder / "training_timeline.py").read_text()
            self.assertIn("SHAPES = range(304, 308)", code)
            self.assertIn("if self.step in SHAPES:", code)

    def test_profile_wraps_live_methods_after_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = integrated_profile.stage(Path(tmp).resolve() / "snapshot")
            launch, _, pins = allrank_stage.rehearsal(folder, "worker-3")
            self.assertNotIn("--submit", launch)
            self.assertEqual(
                pins,
                (
                    integrated_profile.PLAN,
                    integrated_profile.HELPERS,
                    integrated_profile.TIMELINE,
                ),
            )
            rank = (folder / "stack_joint_pair_rank.py").read_text()
            self.assertLess(
                rank.index("latency_trial.instrument("),
                rank.index("training_timeline.instrument("),
            )
            self.assertIn(
                "live_gate.install(", (folder / "latency_trial.py").read_text()
            )

    def test_no_missing_ranks(self):
        self.assertEqual(set(allrank_report.STEPS.values()), set(range(4)))
        trial = clock(3)
        trial["capture"] = [303, 308]
        observed = combined_report.clocks(trial, 3)
        self.assertEqual(
            [r["step"] for r in observed["rows"] if "capture_offsets_ms" in r],
            list(range(303, 309)),
        )
        with self.assertRaises(ValueError):
            allrank_report.report.panel([], shaped=True)


if __name__ == "__main__":
    unittest.main()
