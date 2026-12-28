"""Staged, scheduler-free comparison of two synthetic synchronous 768 runs."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import gate_pair as reader
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_gate_rank import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_residual_pair import stamp
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (100, 101)


class GatePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
        plan = cls.plan = rerun.prepare(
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
            gate_pair=True,
        )
        rerun.gate_pair_plan(plan)
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        cls.scripts = [
            (compare_runs.attempt(root, "candidate", key) / "job").read_text()
            for key in rerun.GATE_KEYS
        ]
        cls.unfused, cls.gated = (
            make_arm(root, cls.ref, key, job, seconds)
            for key, job, seconds in zip(rerun.GATE_KEYS, JOBS, (5, 4), strict=True)
        )
        stamp(cls.gated[1], spike=True)
        for _, run, _ in (cls.unfused, cls.gated):
            replay = run / "replay/epoch-00002"
            replay.mkdir(parents=True)
            for rank in range(8):
                (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
        cls.proofs = [
            cls.gated[0] / f"rank-{rank}/gate-coverage.json" for rank in range(8)
        ]
        for rank, path in enumerate(cls.proofs):
            write(path, rows(rank, list(map(int, SCHEDULES[42]))))

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", *map(str, JOBS)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(reader.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_dry_launch_and_postcheck(self):
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        self.assertEqual(
            tuple(rerun.GATE_KEYS), ("candidate-unfused", "candidate-gated")
        )
        for command, script, key, (attempt, run, _) in zip(
            commands,
            self.scripts,
            rerun.GATE_KEYS,
            (self.unfused, self.gated),
            strict=True,
        ):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("01:00:00", command)
            self.assertEqual(
                script.count("exec python scripts/openbind/profiling/gate_rank.py"), 1
            )
            self.assertNotIn("trace_rank.py", script)
            blocks = re.findall(
                r"""python - "\$run" <<'(\w+)'\n(.*?)\n\1\n""", script, re.S
            )
            (code,) = [block for _, block in blocks if "gate_rank.coverage" in block]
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

    def test_staged_report(self):
        result = self.stdin()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in (
            "sha256",
            "private",
            "example",
            str(self.root),
            "receiver",
            "state-",
        ):
            self.assertNotIn(marker, result.stdout)
        report = json.loads(result.stdout)
        a, b, c = report["unfused"], report["gated"], report["comparison"]
        self.assertEqual(report["reference_job"], 9310)
        self.assertEqual((a["job"], b["job"]), JOBS)
        self.assertEqual(a["resources"], b["resources"])
        self.assertEqual(a["coverage"]["rank_updates"], 0)
        self.assertEqual(a["coverage"]["fused_calls"], 0)
        self.assertEqual(b["coverage"]["rank_updates"], 1600)
        self.assertEqual(b["coverage"]["recycles"], 8 * 287)
        self.assertEqual(b["coverage"]["fused_calls"], 285792)
        self.assertEqual(b["coverage"]["grad_dense"], 83200)
        self.assertEqual(b["telemetry"]["joules"], 630 * 720 * 8)
        self.assertEqual(b["power"]["full_near_limit"], 90 * 8)
        self.assertEqual(b["valid_tokens_per_second"], 602)
        self.assertEqual(c["matched_samples"], 1600)
        self.assertEqual(c["matched_rank_heights"], 1600)
        self.assertEqual(c["matched_replay_ranks"], 8)
        self.assertEqual(c["compiled_calls_per_run"], 51200)
        self.assertEqual(c["speedup"], 1.25)
        self.assertEqual(c["p95_saved_s"], 1)
        self.assertEqual(c["all_updates_saved_s"], 200)
        self.assertEqual(c["worst_step"], 230)
        self.assertEqual(c["max_abs_mean_loss_delta"], 1 / 8)
        self.assertEqual(c["max_abs_rank_preclip_delta"], 19)
        self.assertAlmostEqual(c["mean_capped_norm_delta"], 9 / 1600)

    def test_reject_plan_order_and_changed_files(self):
        for change in (
            dict(jobs=self.plan["jobs"][::-1]),
            dict(case="receiver-pair"),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(stop=399),
            dict(shared_prefetch=12),
            dict(nodes=2),
            dict(receive=True),
            *({field: "f" * 64} for field in rerun.gate_files()),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_gate_pair(self.plan | change)
        for jobs in ((101, 100), (9310, 101), (100, 100)):
            with self.assertRaises(ValueError):
                reader.extract(self.root, *jobs)
        path = self.root / "candidate/src/scripts/openbind/profiling/gate_fast.py"
        with replaced(path, path.read_text(), "# changed\n"):
            result = self.stdin()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr.strip(), "Gate pair verification failed")

    def test_consistent_proofs_for_wrong_draws(self):
        with ExitStack() as files:
            for path in self.proofs:
                checks = reader.read(path)
                checks[0]["proof"], checks[1]["proof"] = (
                    checks[1]["proof"],
                    checks[0]["proof"],
                )
                files.enter_context(
                    replaced(path, path.read_text(), json.dumps(checks))
                )
            with self.assertRaisesRegex(ValueError, "recycle schedule"):
                reader.extract(self.root, *JOBS)

    def test_device_changed_consistently_with_monitor(self):
        _, run, sensors = self.gated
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
            self.assertRaisesRegex(ValueError, "rank placement"),
        ):
            reader.extract(self.root, *JOBS)

    def test_require_replay_coverage_and_identity(self):
        for path, old, new in (
            (self.proofs[-1], '"fused_calls": 156', '"fused_calls": 155'),
            (
                self.unfused[0] / "rank-3/resource-check.json",
                '"step": 400',
                '"step": 244',
            ),
            (self.ref[1] / "chunk-00001.json", '"height": 3991', '"height": 3992'),
            (self.unfused[1] / "dispatch.json", ": 492", ": 491"),
            (self.gated[0] / "node", "private", "other"),
            (self.gated[2] / "gpu-00006.json", "[230, 122]", "[230, 123]"),
            (self.gated[1] / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"),
        ):
            with (
                self.subTest(file=path.name),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.root, *JOBS)
        extra = self.unfused[0] / "rank-0/gate-coverage.json"
        extra.write_bytes(self.proofs[0].read_bytes())
        try:
            with self.assertRaises(ValueError):
                reader.extract(self.root, *JOBS)
        finally:
            extra.unlink()


if __name__ == "__main__":
    unittest.main()
