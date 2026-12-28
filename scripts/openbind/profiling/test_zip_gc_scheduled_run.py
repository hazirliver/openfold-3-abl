"""Validate scheduled and ordinary background delivery with an identical timer."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, zip_receive
from scripts.openbind.profiling import zip_gc_activity as reader
from scripts.openbind.profiling.phase_followup import numeric
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_gc_activity import campaign
from scripts.openbind.profiling.test_zip_gc_schedule import example


class ScheduledRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign(cls, scheduled=True)
        for rank in range(8):
            dest = f"rank-{rank}/receiver.json"
            shutil.copyfile(cls.receive[0] / dest, cls.sync[0] / dest)
            for scheduled, seconds, (attempt, _, _) in (
                (False, 5, cls.sync),
                (True, 4, cls.receive),
            ):
                payload, trace = example(rank, scheduled, seconds)
                directory = attempt / f"rank-{rank}"
                write(directory / "gc-schedule.json", payload)
                write(directory / "trainer-gc.json", trace)

    def execute(self, program):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "95001", "95002"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(program.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_options(self):
        cli = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--pairs",
            "1",
            "--zip-wide-12",
            "--zip-gc-schedule",
        ]
        node = ["--node", "worker-6"]
        pair = ["--zip-receiver-pair"]
        for extra in (
            node,
            pair,
            pair + node + ["--receiver-first"],
            pair + node + ["--zip-gc-observe"],
        ):
            self.assertEqual(
                subprocess.run(cli + extra, capture_output=True).returncode, 2
            )
        result = subprocess.run(
            cli + pair + node, capture_output=True, check=True, text=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        zip_receive.validate_plan(plan)
        for k, expected in (
            ("gc_schedule_sha256", rerun.GC_SCHEDULE),
            ("gc_schedule_rank_sha256", rerun.GC_SCHEDULE_RANK),
        ):
            self.assertEqual(plan[k], expected)
            for v in ("d" * 64, None):
                with self.assertRaises(ValueError):
                    zip_receive.validate_plan(plan | {k: v})
            with self.assertRaises(ValueError):
                zip_receive.validate_plan({f: x for f, x in plan.items() if f != k})

    def test_worker_and_full_analysis(self):
        result = self.execute(zip_receive)
        self.assertEqual(result.returncode, 0, result.stderr)
        pair = json.loads(result.stdout)
        self.assertEqual(pair["comparison"]["matched_samples"], 1600)
        result = self.execute(reader)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["pair"], pair)
        self.assertTrue(numeric(data))
        for role, n in (("control", 16), ("scheduled", 128)):
            self.assertEqual(pair[role]["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(data[role]["schedule"]["timed_explicit_count"], n)
            self.assertIn("ready", data[role]["groups"])

    def test_rejects_crossed_roles_and_changed_sources(self):
        for path, before, after in (
            (
                self.sync[0] / "rank-4/gc-schedule.json",
                '"scheduled": false',
                '"scheduled": true',
            ),
            (
                self.receive[0] / "rank-7/gc-schedule.json",
                '"other_gen2_count": 1',
                '"other_gen2_count": 0',
            ),
            (
                self.root
                / "candidate/src/scripts/openbind/profiling/zip_gc_scheduled_rank.py",
                "import os",
                "import os  ",
            ),
        ):
            with replaced(path, before, after):
                result = self.execute(zip_receive)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("private", result.stderr)

    def test_dry_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "S01",
                rerun.BASE,
                1,
                turbo_runtime=8399,
                zip_wide_12=True,
                zip_receiver_pair=True,
                zip_gc_schedule=True,
            )
            plan.update(nodes=1, per_node=8, train_seed=42)
            write(root / "plan.json", plan)
            result = subprocess.run(
                ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            commands = (root / "submission/commands").read_text().splitlines()
            self.assertEqual(len(commands), 2)
            self.assertIn("--dependency=afterok:100", commands[1])
            for command, key in zip(commands, zip_receive.KEYS, strict=True):
                self.assertIn("-t 00:45:00", command)
                folder = Path((root / "candidate/plan" / key).read_text().strip())
                self.assertEqual(
                    (folder / "job")
                    .read_text()
                    .count(
                        "exec python scripts/openbind/profiling/"
                        "zip_gc_scheduled_rank.py"
                    ),
                    1,
                )
