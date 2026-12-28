"""Check an offline combined campaign using existing five-update fixtures."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_index_optimizer_smoke as base
from scripts.openbind.profiling import test_tpf_concurrent_prefix as cold
from scripts.openbind.profiling import tpf_optimizer_prefix as replay
from scripts.openbind.profiling.test_graph_depth import write

JOB = 11020


class Launcher(unittest.TestCase):
    def test_published_window(self):
        from scripts.openbind.profiling import hopper_scorecard as card

        path = card.ROOT / "tpf-optimizer-768-prefix.json"
        self.assertEqual(
            replay.stage.rerun.sha(path),
            "bcd9f5a9329b293f1524a9b99b011b342f7d833eb16c35e49e538a6e179f491e",
        )
        data = replay.validate(card.read(path), 10110)
        checks = data["indexed"]
        self.assertEqual(checks["optimizer"]["clipped"], 0)
        self.assertEqual(checks["index"]["reference_splits"], 622)
        self.assertEqual(checks["additions"]["peak_allocated_bytes"], 53625314816)
        self.assertAlmostEqual(
            data["kernels"]["timing"]["exposed_build_s"], 12.243842545
        )

    def test_qualification(self):
        replay.prior()

    def test_gate_before_transport(self):
        with (
            patch.object(replay, "prior", side_effect=ValueError),
            patch.object(replay.stage, "stage") as stage,
            patch.object(replay.subprocess, "run") as transport,
        ):
            for mode in ("check", "submit", "invalid"):
                with self.assertRaises(ValueError):
                    replay.launch("worker-6", mode)
            stage.assert_not_called()
            transport.assert_not_called()

    def test_one_action(self):
        calls = []
        with (
            patch.object(replay, "prior", side_effect=lambda: calls.append("prior")),
            patch.object(
                replay.stage,
                "stage",
                side_effect=lambda p: p / "scripts/openbind/profiling",
            ),
            patch.object(
                replay.stage, "dry", side_effect=lambda *args: calls.append("dry")
            ),
            patch.object(replay.subprocess, "run") as transport,
        ):
            replay.launch("worker-6", "check")
            self.assertEqual(calls, ["prior", "dry"])
            transport.assert_called_once()
            args = transport.call_args.args[0]
            self.assertEqual(args[-1], "--check")
            self.assertNotIn("--submit", args)
            self.assertIn("--candidate-smoke", args)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner = SimpleNamespace(stage=replay.stage.stage, rerun=base.run.rerun)
        with patch.object(base, "run", runner):
            base.Smoke.setUpClass.__func__(cls)
        case = cls.case
        case.run_dir = case.run_dir.rename(
            case.run_dir.with_name(f"compare-turbo-768-{JOB}")
        )
        (case.attempt / "run").write_text(str(case.run_dir))
        (case.attempt / "id").write_text(str(JOB))
        (case.root / "submission/ids").write_text(f"candidate candidate-smoke {JOB}\n")
        cls.code = replay.emit()

    @classmethod
    def prefix(cls):
        attempt = cls.case.attempt
        if not (attempt / "joint-build.json").is_file():
            rows = iter(cold.old.prior()[1])
            for rank in range(8):
                write(
                    attempt / f"rank-{rank}/joint-checks.json",
                    [
                        dict(step=i, rank=rank, proof=next(rows))
                        for i in range(201, 206)
                    ],
                )
            with patch.object(cold, "JOB", JOB):
                cold.fixture(attempt, "concurrent")
        return base.Smoke.prefix.__func__(cls)

    def reader(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            cwd=self.case.root,
            env=self.case.env,
            capture_output=True,
            text=True,
            input=self.code,
        )

    def test_all_checks_required(self):
        out = self.reader()
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn(str(self.case.root), out.stdout)
        data = json.loads(out.stdout)
        checked = replay.collect(data, JOB)
        self.assertEqual(checked["indexed"]["optimizer"], self.summary)
        self.assertEqual(checked["indexed"]["additions"]["exact_tensors"], 1680)
        joint = checked["kernels"]
        self.assertEqual(joint["timing"]["exposed_build_s"], 15.3)
        self.assertEqual(joint["totals"]["attention"]["checked_backward"], 4160)
        self.assertEqual(replay.validate(checked, JOB), checked)
        for change in (
            lambda d: d["indexed"]["optimizer"].update(resets=0),
            lambda d: d["indexed"]["index"].update(helpers=0),
            lambda d: d["indexed"]["additions"].update(exact_tensors=0),
            lambda d: d["kernels"].update(job=JOB + 1),
            lambda d: d["kernels"]["timing"].update(exposed_build_s=0),
            lambda d: d["kernels"]["per_rank_update"].pop(),
            lambda d: d["kernels"]["startup"]["master"].update(mode="serial"),
        ):
            altered = deepcopy(checked)
            change(altered)
            with self.assertRaises(ValueError):
                replay.validate(altered, JOB)

    def test_independent_proofs(self):
        for file in ("adds-checks", "joint-checks", "index-checks", "fused-counts"):
            path = self.case.attempt / f"rank-7/{file}.json"
            with (
                self.subTest(file=file),
                cold.smoke.change(path, lambda rows: rows.pop()),
            ):
                self.assertNotEqual(self.prefix().returncode, 0)
                self.assertNotEqual(self.reader().returncode, 0)

    def test_build_and_replay_binding(self):
        for file, change in (
            ("startup", lambda row: row.update(mode="serial")),
            ("prefix", lambda row: row.update(index={})),
            ("rank-2/startup", lambda row: row.update(rank=3)),
            ("concurrent-build", lambda row: row.update(job_id=JOB + 1)),
        ):
            path = self.case.attempt / f"{file}.json"
            with self.subTest(file=file), cold.smoke.change(path, change):
                self.assertNotEqual(self.reader().returncode, 0)
