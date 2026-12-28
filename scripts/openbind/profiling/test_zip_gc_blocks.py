"""Offline schedule, private stdin and numerical sensitivity tests."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_zip_gc_activity as fixture
from scripts.openbind.profiling import zip_gc_activity
from scripts.openbind.profiling import zip_gc_blocks as blocks
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_gc_schedule import example
from scripts.openbind.profiling.test_zip_receive import arm


class CollectionBlocks(unittest.TestCase):
    @classmethod
    def execute(cls, program, *jobs):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, jobs or blocks.JOBS)],
            input=program,
            capture_output=True,
            text=True,
            cwd=cls.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
        )

    @classmethod
    def setUpClass(cls):
        def prepare(root, key, job, seconds):
            return arm(root, key, blocks.JOBS[job - 95001], seconds)

        with patch.object(fixture, "arm", prepare):
            fixture.campaign(cls, scheduled=True)
        (cls.root / "submission/ids").write_text(
            "candidate clean-1 9457\ncandidate clean-2 9458\n"
        )
        for rank in range(8):
            name = f"rank-{rank}/receiver.json"
            shutil.copyfile(cls.receive[0] / name, cls.sync[0] / name)
            for scheduled, seconds, attempt in (
                (False, 5, cls.sync[0]),
                (True, 4, cls.receive[0]),
            ):
                payload, trace = example(rank, scheduled, seconds)
                folder = attempt / f"rank-{rank}"
                write(folder / "gc-schedule.json", payload)
                write(folder / "trainer-gc.json", trace)
        cls.program = subprocess.check_output(
            [sys.executable, "-BS", blocks.__file__, "--emit-reader"], text=True
        )
        activity = cls.execute(Path(zip_gc_activity.__file__).read_text())
        result = cls.execute(cls.program)
        activity.check_returncode()
        result.check_returncode()
        cls.original = json.loads(activity.stdout)
        cls.report = json.loads(result.stdout)

    def test_anonymous_roundtrip_and_periods(self):
        report = self.report
        self.assertIs(blocks.verify(report, self.original), report)
        self.assertEqual(report["jobs"], [9457, 9458])
        self.assertEqual(report["wall"]["saved_s"], 180)
        self.assertEqual(report["faster_periods"], 15)
        self.assertEqual(
            [p["last"] for p in report["periods"]], list(range(232, 401, 12))
        )
        self.assertEqual(
            report["max_rank_step_sums"]["ending_before_400"]["updates"], 14
        )
        self.assertEqual(report["max_rank_step_sums"]["intervening"]["updates"], 165)
        self.assertEqual(
            [len(group["windows"]) for group in report["omissions"]], [15, 14]
        )
        for p in report["periods"]:
            self.assertEqual(p["last"] - p["first"], 11)
            self.assertEqual(p["wall"]["saved_s"], 12)
            self.assertEqual(p["max_rank_step_sums"]["intervening"]["saved_s"], 11)
            self.assertEqual(p["max_rank_step_sums"]["ending"]["saved_s"], 1)

        def numeric(value):
            if isinstance(value, dict):
                return all(map(numeric, value.values()))
            if isinstance(value, list):
                return all(map(numeric, value))
            return type(value) in (float, int)

        self.assertTrue(numeric(report))
        self.assertNotIn("private", json.dumps(report))
        files = [self.root / f"{key}.json" for key in ("blocks", "original")]
        for path, row in zip(files, (report, self.original), strict=True):
            write(path, row)
        verified = subprocess.check_output(
            [sys.executable, "-BS", blocks.__file__, "--verify", *files], text=True
        )
        self.assertEqual(json.loads(verified), report["wall"])

    def test_rank_switch_and_both_drains(self):
        activity = deepcopy(self.original)
        times = deepcopy(self.report["rank_seconds"])
        times["control"][0][11] += 1
        times["control"][1][-1] += 2
        activity["pair"]["control"].update(
            timed_seconds=902, seconds_per_update=902 / 180
        )
        activity["pair"]["comparison"].update(
            seconds_saved_per_update=182 / 180, throughput_pct=100 * (902 / 720 - 1)
        )
        activity["control"]["trainer_ms_per_update"] = 902000 / 180
        activity["control"]["groups"]["all"]["rank_ms"] = 5000 + 3000 / 1440
        schedule = activity["control"]["schedule"]
        for subject in (schedule, schedule["ranks"][1]):
            subject["residual_ms"] += 1200
            subject["timed_explicit_ms"] += 1200
        out = blocks.summarize(times, activity)
        self.assertEqual(out["wall"]["control_s"], 902)
        self.assertEqual(out["max_rank_step_sums"]["ending"]["control_s"], 78)
        self.assertEqual(out["omissions"][0]["windows"][-1]["control_s"], 841)
        self.assertEqual(out["omissions"][1]["windows"][-1]["control_s"], 781)
        terminal = out["terminal"]
        self.assertEqual(terminal["without_step_400"]["control_s"], 896)
        self.assertAlmostEqual(
            terminal["without_first_drain"]["control_s"], 902 - 0.302
        )
        self.assertAlmostEqual(terminal["without_residual"]["control_s"], 901 - 0.302)
        self.assertAlmostEqual(
            terminal["without_both_drains"]["control_s"], 901 - 0.604
        )

    def test_reject_inconsistent_local_proof(self):
        for path, value in (
            (("wall", "saved_s"), 1),
            (("periods", 0, "last"), 233),
            (("rank_seconds", "scheduled", 4, 0), float("nan")),
            (("rank_seconds", "control", 7, 100), 0),
            (("rank_seconds", "scheduled", 0, 179), 4.5),
            (("jobs", 0), 9458),
            (("private",), "metadata"),
        ):
            row = deepcopy(self.report)
            parent = row
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            with self.subTest(keys=path), self.assertRaises(ValueError):
                blocks.verify(row, self.original)
        reference = deepcopy(self.original)
        reference["control"]["schedule"]["ranks"][0]["terminal_ms"] += 20
        with self.assertRaises(ValueError):
            blocks.verify(self.report, reference)

    def test_wrong_roles_and_schedule(self):
        bad = self.execute(self.program, 9458, 9457)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
        path = self.receive[0] / "rank-3/gc-schedule.json"
        with replaced(path, '"scheduled": true', '"scheduled": false'):
            bad = self.execute(self.program)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")
            self.assertNotIn("private", bad.stderr)


if __name__ == "__main__":
    unittest.main()
