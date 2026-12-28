"""Rehearse the exact six-arm private reader using synthetic CPU-only logs."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_power_repeat as repeat
from scripts.openbind.profiling import test_stack_adds_pair as additions
from scripts.openbind.profiling import test_stack_optimizer_pair as optimizer
from scripts.openbind.profiling.stack_adds_pair_prepare import adapt as prepare_adds
from scripts.openbind.profiling.stack_optimizer_pair_prepare import adapt as prepare_opt
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_observations import fixture
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign


def _prepare(root, spec):
    plan = additions.prepare(
        root, receiver_pair=True, receiver_loop=spec.job in (9390, 9490)
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    if spec.job == 9490:
        prepare_opt(root, plan)
        (root / "baseline/plan").mkdir()
    elif spec.job == 9518:
        prepare_adds(root, plan)
    else:
        rerun.receiver_pair_plan(plan)
        write(root / "plan.json", plan)
    (root / "candidate/plan").mkdir()
    (root / "submission").mkdir()
    ids = ["candidate candidate-sync " + str(spec.job - 1)] if spec.job < 9490 else []
    ids += [
        f"{r.side} {r.key} {r.job}" for r in repeat.RUNS if r.campaign == spec.campaign
    ]
    (root / "submission/ids").write_text("\n".join(ids) + "\n")


def _arm(root, spec, ref):
    if spec.job in (9490, 9491):
        with patch.object(optimizer, "JOBS", (9490, 9491)):
            folder, run = optimizer.fixture(root, ref, spec.job - 9490)
    elif spec.job >= 9518:
        folder, run = additions.arm(root, ref, spec.key, spec.job, 4)
    else:
        folder, run, _ = make_arm(
            root, ref, spec.key, spec.job, 4, loop=spec.job == 9390
        )
    (folder / "node").write_text(f"private-{spec.group}")
    for rank in range(8):
        # A different order on the second visit requires identity-based matching.
        slot = (rank + (spec.job == 9390)) % 8
        device = f"{spec.group * 100 + slot:064x}"
        path = root / "observations" / spec.key / f"gpu-{rank:05d}.json"
        record = repeat.read(path)
        record["device"] = device
        for r in record["samples"]:
            r["mj"] = (600 + slot * 6) * r["t"] * 1000
            r["watts"] = 595 + slot * 10
            r["reasons"] = 4 if slot == 7 else 1
        write(path, record)
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = path.read_text().splitlines()
        rows[0] = json.dumps(dict(json.loads(rows[0]), device_assignment=device))
        path.write_text("\n".join(rows) + "\n")
    write(run / "summary.json", compare_runs.load_run(run)[0])


class PowerRepeatTest(unittest.TestCase):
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
        ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        for spec in repeat.RUNS:
            root = stage / "profiling" / ("repeat-" + spec.campaign)
            if not root.exists():
                _prepare(root, spec)
            _arm(root, spec, ref)
        output = cls.command()
        if output.returncode:
            raise AssertionError(output.stderr)
        cls.report = json.loads(output.stdout)
        cls.receipts = stage / "receipts"
        cls.receipts.mkdir()
        for spec, run in zip(repeat.RUNS, cls.report["runs"], strict=True):
            path = cls.receipts / (spec.source + "-pair.json")
            row = repeat.read(path) if path.exists() else dict(reference_job=9310)
            row[spec.role] = run
            write(path, row)

    @classmethod
    def command(cls):
        return subprocess.run(
            [sys.executable, "-BS", "-"],
            input=Path(repeat.__file__).read_text(),
            text=True,
            capture_output=True,
            cwd=cls.stage,
            env=dict(os.environ, PYTHONPATH="profiling/repeat-YYSOKNYM/candidate/src"),
        )

    def test_staged_runs_and_anonymity(self):
        report = repeat.validate(self.report, self.receipts)
        rows = report["runs"]
        self.assertEqual([r["group"] for r in rows], [1, 1, 2, 2, 1, 1])
        self.assertEqual([r["job"] for r in rows], [9358, 9390, 9490, 9491, 9518, 9519])
        self.assertEqual(rows[0]["boards"], rows[1]["boards"])
        for r in rows:
            self.assertEqual(r["power"]["mean_counter_w"], 621)
            self.assertEqual(r["power"]["power_cap_samples"], r["boards"][7]["samples"])
            # Two of the six lowest-exposure boards exceed 630 W at full load.
            board = r["boards"][4]
            self.assertAlmostEqual(
                r["spread"]["lowest_six_mean_full_near_pct"],
                100 * board["full_gpu"] / (3 * board["samples"]),
            )
            self.assertEqual(r["boards"][4]["intervals_near"], 0)
            self.assertEqual(
                r["boards"][5]["intervals_near"], r["boards"][5]["intervals"]
            )
            self.assertEqual(r["boards"][5]["counter_w"], 630)
            self.assertEqual(r["boards"][5]["median_w"], 645)
        for marker in (
            "private",
            "device",
            "rank-",
            "sha256",
            "repeat-",
            str(self.stage),
            "0" * 32,
        ):
            self.assertNotIn(marker, json.dumps(report))

    def test_archive_reconciliation(self):
        for change in (
            lambda r: r.update(group=2),
            lambda r: r.update(job=9490),
            lambda r: r.update(seconds_per_update=0.01),
            lambda r: r["boards"][0].update(raw="private"),
            lambda r: r["boards"][0].update(counter_w=1),
            lambda r: r["boards"][0].update(near_limit=1),
            lambda r: r["boards"][0].update(power_cap_samples=False),
            lambda r: r["boards"][0].update(full_w=float("inf")),
            lambda r: r["power"].update(p95_w=1),
            lambda r: r["telemetry"].update(temp=10),
            lambda r: r["spread"].update(median_counter_w=0),
        ):
            bad = copy.deepcopy(self.report)
            change(bad["runs"][0])
            with self.assertRaises(ValueError):
                repeat.validate(bad, self.receipts)
        with self.assertRaises(ValueError):
            repeat.validate(self.report)

    def test_incomplete_placement_or_campaign(self):
        a, b = (
            tuple(f"{i:064x}" for i in range(8)),
            tuple(f"{i:064x}" for i in range(8, 16)),
        )
        groups = {}
        self.assertEqual(repeat._placement(groups, 1, "a", a), a)
        for group, host, ids in (
            (2, "a", b),
            (2, "b", a[:1] + b[1:]),
            (1, "a", b),
            (1, "b", a),
            (2, "b", b[1:]),
        ):
            with self.assertRaises(ValueError):
                repeat._placement(groups, group, host, ids)
        path = self.stage / "profiling/repeat-hPOFAmYe/submission/ids"
        with replaced(path, "9358", "9359"):
            error = self.command()
            self.assertNotEqual(error.returncode, 0)
            self.assertFalse(error.stdout)
            self.assertNotIn(str(self.stage), error.stderr)


class SampleTests(unittest.TestCase):
    def test_timed_half_open_and_adjacent_intervals(self):
        record = fixture()
        for row in record["samples"]:
            row.update(limit_w=700, gpu=100, watts=630 if 42 <= row["t"] < 402 else 699)
        result = repeat.board(record)
        self.assertEqual(result["full_near_limit"], 180)
        self.assertEqual(result["peak_w"], 630)
        self.assertEqual(result["intervals"], 179)
        self.assertEqual(result["counter_w"], 100)
        self.assertEqual(result["intervals_near"], 0)
        self.assertEqual(result["power_cap_samples"], 0)
        for change in (dict(limit_w=600), dict(mj=0), dict(gpu=101), dict(reasons=-1)):
            invalid = copy.deepcopy(record)
            invalid["samples"][30].update(change)
            with self.assertRaises(ValueError):
                repeat.board(invalid)


if __name__ == "__main__":
    unittest.main()
