"""Exercise staged residual exports with synthetic 1×8 logs and no scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import residual_pair as reader
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (100, 101)


def stamp(run, *, spike=False):
    for rank in range(8):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row, digit in zip(rows[1:-2], SCHEDULES[42], strict=True):
            (draw,) = row["microbatches"]
            draw["recycles"] = int(digit)
            if spike and rank == 1 and row["step"] == 230:
                row["loss"] = draw["components"]["loss"] = 2.0
                row["grad_norm"] = draw["grad_norm"] = 20.0
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(run / "summary.json", compare_runs.load_run(run)[0])


class ResidualPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.openbind.profiling.test_residual_fast import example

        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        stamp(cls.ref[1])
        root = cls.root = stage / "profiling/private"
        root.mkdir()
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            candidate_name="stack-compile",
            experiment="stack-compile",
            turbo_runtime=8399,
            shared_prefetch=8,
            residual_pair=True,
        )
        rerun.residual_pair_plan(plan)
        write(root / "plan.json", plan)
        cls.plan = plan
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        cls.scripts = [
            (
                Path((root / "candidate/plan" / key).read_text().splitlines()[-1])
                / "job"
            ).read_text()
            for key in rerun.RESIDUAL_KEYS
        ]
        cls.plain = make_arm(root, cls.ref, "candidate-plain", 100, 5)
        cls.fused = make_arm(root, cls.ref, "candidate-fused", 101, 4)
        stamp(cls.fused[1], spike=True)
        cls.proofs = [
            cls.fused[0] / f"rank-{rank}/residual-coverage.json" for rank in range(8)
        ]
        for rank, path in enumerate(cls.proofs):
            write(
                path,
                [
                    dict(rank=rank, step=i, proof=example(recycles=int(r)))
                    for i, r in enumerate(SCHEDULES[42], 201)
                ],
            )

    def test_dependent_clean_jobs(self):
        first, second = (self.root / "submission/commands").read_text().splitlines()
        self.assertNotIn("--dependency", first)
        self.assertIn("--dependency=afterok:100", second)
        self.assertIn("--kill-on-invalid-dep=yes", second)
        for command, job, key, (attempt, run, _) in zip(
            (first, second),
            self.scripts,
            rerun.RESIDUAL_KEYS,
            (self.plain, self.fused),
            strict=True,
        ):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("01:00:00", command)
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/residual_fast.py"), 1
            )
            code = job.split("<<'RECEIVER'\n")[1].split("\nRECEIVER\n")[0]
            check = subprocess.run(
                [sys.executable, "-B", "-S", "-", str(run)],
                cwd=self.root,
                env=dict(
                    os.environ,
                    PYTHONPATH="candidate/src",
                    PAIR_ROOT=str(self.root),
                    ATTEMPT=str(attempt),
                    RUN_KEY=key,
                    STAGE=str(self.root.parents[1]),
                ),
                input=code,
                capture_output=True,
                text=True,
            )
            self.assertEqual(check.returncode, 0, check.stderr)

    def test_reject_drift(self):
        for change in (
            {"jobs": self.plan["jobs"][::-1]},
            {"case": "receiver-pair"},
            {"receiver_sha256": rerun.RECEIVER_SHA256},
            {"stop": 399},
            {"nodes": 2},
            {"shared_prefetch": 12},
            *({field: "f" * 64} for field in rerun.residual_files()),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_residual_pair(self.plan | change)

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", *map(str, JOBS)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(reader.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_staged_report(self):
        run = self.stdin()
        self.assertEqual(run.returncode, 0, run.stderr)
        for marker in ("sha256", "private", "example", str(self.root), "receiver"):
            self.assertNotIn(marker, run.stdout)
        result = json.loads(run.stdout)
        a, b, c = result["plain"], result["fused"], result["comparison"]
        self.assertEqual(result["reference_job"], 9310)
        self.assertEqual((a["job"], b["job"]), JOBS)
        self.assertEqual(a["resources"], b["resources"])
        self.assertEqual(a["coverage"]["fused_calls"], 0)
        self.assertEqual(b["coverage"]["rank_updates"], 1600)
        self.assertEqual(b["coverage"]["fused_calls"], 1_143_168)
        self.assertEqual(b["coverage"]["transposed"], 285_792)
        self.assertEqual(b["telemetry"]["joules"], 630 * 720 * 8)
        self.assertEqual(b["power"]["full_near_limit"], 90 * 8)
        self.assertEqual(b["valid_tokens_per_second"], 602)
        self.assertEqual(c["compiled_calls_per_run"], 51200)
        self.assertEqual(c["speedup"], 1.25)
        self.assertEqual(c["p95_saved_s"], 1)
        self.assertEqual(c["all_updates_saved_s"], 200)
        self.assertEqual(c["worst_step"], 230)
        self.assertEqual(c["max_abs_mean_loss_delta"], 1 / 8)
        self.assertAlmostEqual(c["mean_capped_norm_delta"], 9 / 1600)

    def test_valid_counts_wrong_draw_order(self):
        with ExitStack() as files:
            for path in self.proofs:
                rows = reader.read(path)
                rows[0]["proof"], rows[1]["proof"] = rows[1]["proof"], rows[0]["proof"]
                files.enter_context(replaced(path, path.read_text(), json.dumps(rows)))
            with self.assertRaisesRegex(ValueError, "recycle schedule"):
                reader.extract(self.root, *JOBS)

    def test_changed_device_despite_matching_sensors(self):
        _, run, sensors = self.fused
        summary = run / "summary.json"
        device = reader.read(sensors / "gpu-00001.json")["device"]
        with (
            replaced(run / "metrics/rank-00001.jsonl", device, "c" * 64),
            replaced(sensors / "gpu-00001.json", device, "c" * 64),
            replaced(
                summary,
                reader.read(summary)["provenance"]["placement"],
                compare_runs.load_run(run)[0]["provenance"]["placement"],
            ),
            self.assertRaisesRegex(ValueError, "same ordered H100"),
        ):
            reader.extract(self.root, *JOBS)

    def test_order_sources_and_redaction(self):
        for jobs in ((101, 100), (9310, 101), (100, 100)):
            with self.assertRaises(ValueError):
                reader.extract(self.root, *jobs)
        path = self.root / "candidate/src/scripts/openbind/profiling/residual_fast.py"
        with replaced(path, path.read_text(), "# changed\n"):
            run = self.stdin()
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")
            self.assertEqual(run.stderr.strip(), "Residual pair verification failed")

    def test_require_coverage_and_matched_runs(self):
        for path, old, new in (
            (self.proofs[-1], '"fused_calls": 624', '"fused_calls": 623'),
            (
                self.plain[0] / "rank-3/resource-check.json",
                '"step": 400',
                '"step": 244',
            ),
            (self.ref[1] / "chunk-00001.json", '"height": 3991', '"height": 3992'),
            (self.plain[1] / "dispatch.json", ": 492", ": 491"),
            (self.fused[0] / "node", "private", "other"),
            (self.fused[2] / "gpu-00006.json", "[230, 122]", "[230, 123]"),
        ):
            with (
                self.subTest(file=path.name),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, *JOBS)
        plain = self.plain[0] / "rank-0/residual-coverage.json"
        plain.write_bytes(self.proofs[0].read_bytes())
        try:
            with self.assertRaises(ValueError):
                reader.extract(self.root, *JOBS)
        finally:
            plain.unlink()
