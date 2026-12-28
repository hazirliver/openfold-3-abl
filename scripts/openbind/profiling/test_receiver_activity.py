"""Check the distinction between trainer time, rank time and sampled activity."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import receiver_activity as reader


class ReceiverActivityTest(unittest.TestCase):
    def setUp(self):
        self.steps = [
            dict(
                rank=r,
                step=t,
                phase="timed",
                seconds=5 if r == 0 else 4,
                joules=1600,
                gpu=80,
            )
            for r in reader.RANKS
            for t in reader.STEPS
        ]
        self.summary = dict(timed_seconds=900, telemetry=dict(joules=1440 * 1600))

    def test_time_weighted(self):
        rows = reader.reconcile(self.steps, self.summary)
        b = {k: v | dict(seconds=4, gpu=90) for k, v in rows.items()}
        cycles = {t: t % 4 for t in reader.STEPS}
        draws = {
            k: dict(wait_ns=k[1] * 10**6, ready_minus_request_ns=int(k[0] == 240))
            for k in rows
        }
        result = reader.summarize(rows, b, cycles, draws)
        self.assertEqual(result["ready"]["updates"], 179)
        self.assertEqual(result["late"]["updates"], 1)
        self.assertEqual(result["late"]["max_wait_ms"], 7)
        (event,) = result["late_events"]
        self.assertEqual((event["step"], event["late_ranks"]), (240, 8))
        self.assertEqual([v["step"] for v in event["neighbors"]], [239, 241])
        self.assertEqual([g["updates"] for g in result["by_recycles"]], [45] * 4)
        g = result["all"]
        self.assertEqual(g["saved_ms"], 125)
        self.assertAlmostEqual(g["active_saved_ms"], -300)
        self.assertAlmostEqual(g["inactive_saved_ms"], 425)
        self.assertAlmostEqual(g["receive"]["watts"], 400)
        self.assertAlmostEqual(g["sync"]["watts"], 1600 / 4.125)
        cycles[240] = 4
        with self.assertRaises(ValueError):
            reader.summarize(rows, b, cycles, draws)

    def test_both_hosts(self):
        ranks = range(16)
        steps = self.steps + [dict(row, rank=row["rank"] + 8) for row in self.steps]
        summary = dict(timed_seconds=900, telemetry=dict(joules=2880 * 1600))
        rows = reader.reconcile(steps, summary, ranks)
        draws = {key: dict(wait_ns=500, ready_minus_request_ns=-1000) for key in rows}
        for r in (6, 15):
            draws[240, r] = dict(wait_ns=1_000_000 * r, ready_minus_request_ns=r)
        cycles = {t: t % 4 for t in reader.STEPS}
        q = reader.summarize(rows, rows, cycles, draws, ranks)
        self.assertEqual(q["ready"]["updates"], 179)
        (event,) = q["late_events"]
        self.assertEqual((event["rank"], event["late_ranks"]), (15, 2))
        self.assertEqual(event["receive"]["seconds"], 4.125)
        self.assertEqual(q["late"]["max_wait_ms"], 15)
        with self.assertRaises(ValueError):
            reader.reconcile(steps[:-1], summary, ranks)
        with self.assertRaises(ValueError):
            reader.summarize(rows, rows, cycles, draws)

    def test_coverage(self):
        for rows in (
            self.steps[:-1],
            [self.steps[1]] + self.steps[1:],
            [self.steps[0] | dict(joules=100)] + self.steps[1:],
            [self.steps[0] | dict(seconds=10)] + self.steps[1:],
        ):
            with self.assertRaises(ValueError):
                reader.reconcile(rows, self.summary)

    def test_stack16_staged(self):
        """Read both candidate roles with the actual staged 16-rank helpers."""
        from scripts.openbind.profiling import test_stack16_delivery as fixture

        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        with patch.object(fixture, "JOBS", (9551, 9552)):
            root, _, arms = fixture.paired(stage)
        # The second host uses a different clock origin. Only rank 15 is
        # late on step 240, an otherwise ready step in the synthetic data.
        path = arms[1][0] / "rank-15/receiver.json"
        receipt = reader.read(path)
        draw = receipt["deliveries"]["draws"][39]
        draw.update(wait_ns=3_000_000, ready_minus_request_ns=2_000_000)
        fixture.write(path, receipt)

        def run(*jobs):
            return subprocess.run(
                [sys.executable, "-BS", "-", *map(str, jobs)],
                cwd=root,
                env=dict(os.environ, PYTHONPATH="candidate/src"),
                input=Path(reader.__file__).read_text(),
                capture_output=True,
                text=True,
            )

        proc = run(9551, 9552)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(str(stage), proc.stdout)
        result = json.loads(proc.stdout)
        self.assertEqual(result["jobs"], [9551, 9552])
        self.assertEqual((result["world_size"], result["crop"]), (16, 768))
        self.assertEqual(result["trainer_saved_ms"], 0)
        self.assertEqual(result["all"]["updates"], 180)
        self.assertEqual(result["late"]["updates"], 91)
        self.assertEqual(len(result["late_draws"]), 90 * 16 + 1)
        (event,) = [e for e in result["late_events"] if e["step"] == 240]
        self.assertEqual((event["rank"], event["late_ranks"]), (15, 1))
        self.assertEqual(event["wait_ms"], 3)
        self.assertEqual(event["peers"]["watts"], 630)
        self.assertEqual(event["waiting"]["seconds"], 2)
        self.assertEqual(event["sync"]["joules"], 1260)
        self.assertNotEqual(run(9552, 9551).returncode, 0)
        draw["ordinal"] = 41
        fixture.write(path, receipt)
        bad = run(9551, 9552)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
