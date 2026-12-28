"""Offline stage with five ordered synthetic comparisons and no user data."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import zip_retention_variation as reader
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_index import arm as suffix_arm
from scripts.openbind.profiling.test_zip_receive import arm as gc_arm
from scripts.openbind.profiling.test_zip_suffix import calls, marker


def create(stage, spec):
    root = stage / "profiling" / f"repeat-{spec.name}"
    root.mkdir(parents=True)
    reverse = spec.control > spec.treatment
    flags = (
        dict(
            zip_suffix_pair=True,
            zip_suffix_receiver=True,
            suffix_first=reverse,
            zip_suffix_gc=spec.control in reader.WITH_GC,
        )
        if spec.retention
        else dict(zip_receiver_pair=True, zip_gc_clean=True, receiver_first=reverse)
    )
    plan = rerun.prepare(
        root, "S01", rerun.BASE, 1, turbo_runtime=8399, zip_wide_12=True, **flags
    )
    write(root / "plan.json", plan | dict(nodes=1, per_node=8, train_seed=42))
    (root / "submission").mkdir()
    ledger = []
    for job, (side, key, _) in zip(
        sorted((spec.control, spec.treatment)), plan["jobs"], strict=True
    ):
        ledger.append(f"{side} {key} {job}\n")
        if spec.retention:
            attempt, run, _ = suffix_arm(root, side, job, 4)
            write(run / "dispatch.json", calls(side))
            if side == "candidate":
                with (attempt / "job.log").open("a") as stream:
                    stream.writelines(marker(r) for r in range(8))
        else:
            attempt, run, _ = gc_arm(root, key, job, 4)
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            folder.mkdir(exist_ok=True)
            row = record(rank, 200)
            row["deliveries"]["prefetch"] = 12
            write(folder / "receiver.json", row)
            write(folder / "resource-check.json", row["resources"])
            if not spec.retention or spec.control in reader.WITH_GC:
                write(
                    folder / "gc-counts.json",
                    sample(rank, job in reader.WITH_GC),
                )
        if job in (9528, 9569):
            path = run / "metrics/rank-00002.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for update in rows[1:-2]:
                norm = {201: 12, 227: 30, 300: 10}.get(update["step"], 1)
                loss = {201: 2, 227: 3, 300: 1.5}.get(update["step"], 1)
                (draw,) = update["microbatches"]
                update["grad_norm"] = draw["grad_norm"] = norm
                update["loss"] = draw["components"]["loss"] = loss
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            write(run / "summary.json", compare_runs.load_run(run)[0])
    (root / "submission/ids").write_text("".join(ledger))
    return root


class Variation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.roots = [create(stage, spec) for spec in reader.PAIRS]
        cls.reverse = create(stage, reader.REVERSE)
        # The synthetic trees all contain today's reader revisions. Only
        # substitute pins in the disposable stdin body, never in production.
        cls.code = Path(reader.__file__).read_text()
        for spec in reader.PAIRS:
            mod = reader.zip_suffix if spec.retention else reader.zip_receive
            cls.code = cls.code.replace(spec.reader, rerun.sha(Path(mod.__file__)))

    def run_cli(self, code, *options):
        return subprocess.run(
            [sys.executable, "-BS", "-", *options],
            input=code,
            env=dict(os.environ, PYTHONPATH="profiling/repeat-2hEDSt6P/candidate/src"),
            cwd=self.stage,
            capture_output=True,
            text=True,
        )

    def test_report(self):
        result = self.run_cli(self.code)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        runs = {r["job"]: r for r in report["runs"]}
        self.assertEqual(len(runs), 10)
        self.assertEqual(
            [j for j in runs if runs[j]["scheduled"]], [9482, 9523, 9527, 9528]
        )
        self.assertEqual([j for j in runs if runs[j]["retained"]], [9456, 9486, 9528])
        self.assertEqual(report["regular_controls"]["ranges"]["clips"], [0, 0])
        self.assertEqual(report["earlier"]["ranges"]["clips"], [0, 1])
        self.assertEqual(report["scheduled_controls"]["ranges"]["clips"], [0, 1])
        self.assertEqual(runs[9528]["peak_preclip"], 30)
        self.assertEqual(
            [p["delta"]["clips"] for p in report["pairs"]], [0, 0, 1, 1, 2]
        )
        self.assertAlmostEqual(report["pairs"][-1]["delta"]["mean_loss"], 3.5 / 1600)
        latest = report["latest"]
        self.assertEqual(latest["earlier_jobs_clipping_at_peak"], 2)
        self.assertEqual(latest["clips_seen_earlier"], 1)
        self.assertEqual(latest["clips_unseen_in_other_nine"], 1)
        self.assertEqual(latest["shared_unclipped"], 1598)
        self.assertAlmostEqual(latest["shared_unclipped_capped_contribution"], 9 / 1600)
        self.assertAlmostEqual(latest["shared_unclipped_loss_contribution"], 0.5 / 1600)
        self.assertAlmostEqual(latest["treatment_clipped_loss_contribution"], 3 / 1600)

        def numeric(obj):
            if isinstance(obj, dict):
                return all(map(numeric, obj.values()))
            if isinstance(obj, list):
                return all(map(numeric, obj))
            return type(obj) in (int, float)

        self.assertTrue(numeric(report))

    def test_reverse(self):
        result = self.run_cli(self.code, "--include-reverse")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(len(report["runs"]), 12)
        self.assertEqual(report["pairs"][-1]["treatment"], 9569)
        self.assertEqual(report["scheduled_controls"]["jobs"], [9482, 9523, 9527, 9570])
        self.assertEqual(report["latest"]["clips_unseen_in_other_eleven"], 0)
        self.assertEqual(report["latest"]["shared_with_first_trial"], 2)
        with replaced(self.reverse / "submission/ids", "9569", "9570"):
            self.assertNotEqual(
                self.run_cli(self.code, "--include-reverse").returncode, 0
            )

    def test_fail_closed(self):
        root = self.roots[0]
        attempt = root / "candidate/cueq-384-off.job9456"
        for path, old, replacement in (
            (root / "submission/ids", "9455", "9457"),
            (
                root / "plan.json",
                '"suffix_receiver_384": true',
                '"suffix_receiver_384": false',
            ),
            (
                root / "candidate/src/scripts/openbind/profiling/zip_suffix.py",
                "import json",
                "# changed",
            ),
            (attempt / "node", "private", "different"),
            (attempt / "audit.json", "audit-8047", "audit-8048"),
            (
                root / "candidate/runs/compare-cueq-384-9456/metrics/rank-00000.jsonl",
                '"loss": 1.0',
                '"loss": 2.0',
            ),
        ):
            with self.subTest(path=path), replaced(path, old, replacement):
                result = self.run_cli(self.code)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("private", result.stderr)
                self.assertNotIn(str(self.stage), result.stderr)
        spec = reader.PAIRS[-1]
        with self.assertRaises(ValueError):
            reader.pair(self.stage, spec._replace(reader="a" * 64))
        count = self.roots[-1] / "baseline/cueq-384-off.job9527/rank-2/gc-counts.json"
        with replaced(count, '"scheduled": true', '"scheduled": false'):
            result = self.run_cli(self.code)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_cross_pair_identity(self):
        # Even separately valid pairs must share the same ordered draws.
        with ExitStack() as edits:
            for side, job in (("baseline", 9455), ("candidate", 9456)):
                run = self.roots[0] / side / f"runs/compare-cueq-384-{job}"
                metrics = run / "metrics/rank-00004.jsonl"
                edits.enter_context(replaced(metrics, '"recycles": 1', '"recycles": 2'))
                summary = run / "summary.json"
                edits.callback(summary.write_bytes, summary.read_bytes())
                write(summary, compare_runs.load_run(run)[0])
            result = self.run_cli(self.code)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
