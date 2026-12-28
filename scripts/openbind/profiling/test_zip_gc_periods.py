"""Exercise the standalone period reader against two synthetic clean campaigns."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_receive
from scripts.openbind.profiling import test_zip_gc_activity as fixture
from scripts.openbind.profiling import zip_gc_periods as reader
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_receive import arm


def campaign(cls, jobs):
    original = rerun.prepare
    reverse = jobs[0] > jobs[1]

    def prepare(*args, **kwargs):
        kwargs.update(zip_gc_observe=False, zip_gc_clean=True, receiver_first=reverse)
        return original(*args, **kwargs)

    def job_arm(root, key, job, seconds):
        return arm(root, key, jobs[job - 95001], seconds)

    run = SimpleNamespace(enterClassContext=cls.enterClassContext)
    with patch.object(rerun, "prepare", prepare), patch.object(fixture, "arm", job_arm):
        fixture.campaign(run)
    ledger = [f"candidate clean-{i} {job}\n" for i, job in enumerate(jobs, 1)]
    (run.root / "submission/ids").write_text(
        "".join(ledger[::-1] if reverse else ledger)
    )
    for r in range(8):
        dest = f"rank-{r}/receiver.json"
        shutil.copyfile(run.receive[0] / dest, run.sync[0] / dest)
        for scheduled, (attempt, folder, sensors) in enumerate((run.sync, run.receive)):
            write(attempt / f"rank-{r}/gc-counts.json", sample(r, bool(scheduled)))
            path = sensors / f"gpu-{r:05d}.json"
            data = json.loads(path.read_text())
            for s in data["samples"]:
                s.update(gpu=60 + 5 * r, watts=420 + r)
            # Slowest cumulative rank switches if we omit the last period.
            if not scheduled and r < 2:
                step, delay = ((232, 1), (400, 2))[r]
                metrics = folder / f"metrics/rank-{r:05d}.jsonl"
                events = [json.loads(line) for line in metrics.read_text().splitlines()]
                events[step - 200]["seconds"] += delay
                events[-2]["timed_seconds"] += delay
                metrics.write_text("".join(json.dumps(e) + "\n" for e in events))
                for b in data["bounds"]:
                    if b[0] >= step:
                        b[1] += delay
            write(path, data)
    write(run.sync[1] / "summary.json", compare_runs.load_run(run.sync[1])[0])
    return run


def execute(root, jobs, module=reader):
    return subprocess.run(
        [sys.executable, "-BS", "-", *map(str, jobs)],
        cwd=root,
        env=dict(os.environ, PYTHONPATH="candidate/src"),
        input=Path(module.__file__).read_text(),
        text=True,
        capture_output=True,
    )


class CleanPeriods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = (9483, 9482)
        cls.fixture = campaign(cls, cls.jobs)
        cls.pair, cls.report = cls.check_pair(cls.fixture.root, cls.jobs)

    @staticmethod
    def check_pair(root, jobs):
        pair = execute(root, jobs, zip_receive)
        report = execute(root, jobs)
        if pair.returncode or report.returncode:
            raise AssertionError(pair.stderr + report.stderr)
        return json.loads(pair.stdout), json.loads(report.stdout)

    def test_roles_and_omitted_periods(self):
        r = self.report
        self.assertIs(reader.verify(r, self.pair), r)
        self.assertEqual(r["jobs"], [9483, 9482])
        self.assertEqual(r["faster_periods"], 15)
        self.assertEqual(r["wall"]["saved_s"], 182)
        self.assertEqual(r["all_updates"]["saved_s"], 202)
        self.assertEqual(r["warmup_drain"]["wall"]["saved_s"], 1)
        self.assertEqual(r["without_step_400"]["saved_s"], 180)
        self.assertEqual([p["last"] for p in r["periods"]], list(range(232, 401, 12)))
        self.assertEqual(
            [p["gen2"]["scheduled"] for p in r["periods"]], [8] * 14 + [16]
        )
        self.assertEqual(r["periods"][-1]["ending"]["saved_s"], 3)
        self.assertEqual(r["periods"][-1]["remainder"]["saved_s"], 11)
        self.assertEqual([len(g["windows"]) for g in r["omissions"]], [15, 14])
        one, two = r["omissions"]
        self.assertEqual(one["windows"][-1]["control_s"], 5 * 168 + 1)
        self.assertEqual(two["windows"][0]["control_s"], 5 * 156 + 2)
        self.assertAlmostEqual(one["min_saved_ms_per_update"], 169000 / 168)
        self.assertAlmostEqual(two["max_saved_ms_per_update"], 158000 / 156)

    def test_sum_vs_rank_totals_and_watts(self):
        groups = self.report["groups"]
        self.assertEqual(groups["all"]["max_rank_step_sums"]["saved_s"], 183)
        self.assertEqual(groups["intermediate"]["wall"]["updates"], 14)
        self.assertEqual(groups["remainder"]["wall"]["updates"], 165)
        self.assertEqual(groups["drain"]["wall"]["updates"], 1)
        total = groups["all"]["control"]
        self.assertEqual(total["rank_s"], 7203)
        self.assertEqual(total["counter_w"], 640)
        self.assertAlmostEqual(total["gauge_w"], (7200 * 423.5 + 420 + 2 * 421) / 7203)
        self.assertAlmostEqual(total["active_rank_s"], 7200 * 0.775 + 0.6 + 2 * 0.65)
        self.assertAlmostEqual(total["inactive_rank_s"] + total["active_rank_s"], 7203)
        for key in ("active_rank_s", "inactive_rank_s", "joules"):
            self.assertAlmostEqual(
                total[key],
                sum(
                    groups[g]["control"][key]
                    for g in ("intermediate", "drain", "remainder")
                ),
            )
        self.assertEqual(groups["all"]["scheduled"]["active_ms_per_rank_update"], 3100)
        self.assertEqual(groups["all"]["scheduled"]["inactive_ms_per_rank_update"], 900)

    def test_forward_unchanged_sign_and_cli(self):
        jobs = (9522, 9523)
        run = campaign(type(self), jobs)
        pair, report = self.check_pair(run.root, jobs)
        self.assertEqual(report, self.report | dict(jobs=list(jobs)))
        paths = [run.root / f"{name}.json" for name in ("report", "pair")]
        for path, data in zip(paths, (report, pair), strict=True):
            write(path, data)
        result = subprocess.run(
            [sys.executable, "-BS", reader.__file__, "--verify", *paths],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(result.stdout), report["wall"])

    def test_no_identifiers(self):
        def numeric(obj):
            if isinstance(obj, dict):
                return all(map(numeric, obj.values()))
            if isinstance(obj, list):
                return all(map(numeric, obj))
            return type(obj) in (float, int)

        self.assertTrue(numeric(self.report))
        self.assertNotIn("private", json.dumps(self.report))

    def test_tampering(self):
        for field, value in (
            ("seconds", 0),
            ("gpu_pct", 101),
            ("gauge_w", float("nan")),
            ("joules", True),
            ("gen2", 0),
            ("joules", 42.0),
        ):
            bad = deepcopy(self.report)
            bad["ranks"]["scheduled"][0][field][-1] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                reader.verify(bad, self.pair)
        bad = deepcopy(self.report)
        bad["periods"][0]["control"]["counter_w"] += 0.1
        with self.assertRaises(ValueError):
            reader.verify(bad, self.pair)
        for area, key in (
            ("telemetry", "joules"),
            ("telemetry", "gpu"),
            ("telemetry", "watts"),
            ("power", "max_rank_update_w"),
            ("gen2", "total"),
        ):
            pair = deepcopy(self.pair)
            pair["control"][area][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.verify(self.report, pair)

    def test_reject_wrong_ledger_or_receipt(self):
        for jobs in (self.jobs[::-1], (9457, 9458), (9522, 9523)):
            result = execute(self.fixture.root, jobs)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertNotIn(str(self.fixture.root), result.stderr)
        path = self.fixture.receive[0] / "rank-7/gc-counts.json"
        with replaced(path, '"scheduled": true', '"scheduled": false'):
            result = execute(self.fixture.root, self.jobs)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
