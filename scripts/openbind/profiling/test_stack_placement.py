"""Rehearse a candidate-only placement with local files and synthetic receipts."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_compile_chunk import receipts
from scripts.openbind.profiling.test_graph_depth import replaced, write


class StackPlacementTest(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--stack-placement",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--per-node",
        "4",
        "--node",
        "worker-1,worker-2",
    ]

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        root = cls.root = stage / "profiling/trial"
        root.mkdir(parents=True)
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            shared_prefetch=8,
            candidate_name="stack-compile",
            experiment="stack-compile",
        )
        rerun.stack_placement_plan(plan)
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-placement").read_text().strip()
        )
        job = cls.job = (attempt / "job").read_text()
        start = "if [[ ${RUN_KEY:-} == candidate-placement ]]; then"
        cls.worker = job[
            job.index(start) : job.index(
                'if [[ -f "$C/src/scripts/openbind/profiling/zip_compare.py"'
            )
        ]
        assert "srun" not in cls.worker and "sbatch" not in cls.worker
        # Only the queue's Python checks, after the local scheduler stub above.
        cls.preflight = (
            (root / "run_pair.sh")
            .read_text()
            .split("<<'PY' > submission/queue\n")[1]
            .split("\nPY\n")[0]
        )
        run = cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        run.mkdir()
        for rank in range(8):
            write(
                run / f"chunk-{rank:05d}.json",
                [dict(row, rank=rank) for row in receipts(False)],
            )
        write(
            run / "dispatch.json",
            {
                "turbo_attention": 360,
                "turbo_trimul": 360,
                "turbo_trimul_fallback": 16,
                "_cueq_triangle_attn": 16,
                rerun.NORM_CALL: 492,
                rerun.GRAD_CALL: 468,
                rerun.PREP_CALL: 1,
                rerun.CHUNK_CALL: 32,
            },
        )
        (stage / "bin").mkdir()
        (stage / "bin/python").symlink_to(sys.executable)
        cls.env = dict(
            PATH=f"{stage / 'bin'}:{os.environ['PATH']}",
            PYTHONPATH=str(root / "candidate/src"),
            PYTHONDONTWRITEBYTECODE="1",
            STAGE=str(stage),
            PAIR_ROOT=str(root),
            PARENT="parent-cueq-384-8051",
            AUDIT_768="audit-8050",
            RUNTIME="8399",
            OF3_PROBE_REFERENCE=rerun.PHASE_PROBE_REFERENCE,
            RUN_KEY="candidate-placement",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="8",
            OF3_PER_NODE="4",
            run=str(run),
        )

    def shell(self, script, **env):
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-euc", script],
            cwd=self.root,
            env=self.env | env,
            text=True,
            capture_output=True,
        )

    def queue(self, **env):
        return subprocess.run(
            [sys.executable, "-B", "-"],
            input=self.preflight,
            cwd=self.root,
            env=self.env | env,
            text=True,
            capture_output=True,
        )

    def test_rehearsal(self):
        result = subprocess.run(
            self.command, check=True, text=True, capture_output=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        rerun.validate_stack_placement(plan)
        self.assertEqual(plan["case"], "candidate-placement")
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text(), "candidate candidate-placement 100\n"
        )
        (call,) = (submission / "commands").read_text().splitlines()
        self.assertIn("-N2 -n8 --ntasks-per-node=4", call)
        self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:4 -t 01:00:00", call)
        self.assertEqual(
            (self.attempt / "config").read_text().strip(), "turbo 768 off 232 238 400 0"
        )
        self.assertFalse((self.attempt / "tools/phase_clock.py").exists())
        self.assertTrue((self.attempt / "tools/compile_chunk.py").is_file())
        self.assertIn("exec python scripts/openbind/pilot_rank.py", self.job)
        self.assertNotIn("tools/rank.sh", self.job)
        self.assertNotIn("partial-verified", self.job)
        self.assertLess(self.job.index("check_audit.py"), self.job.index(self.worker))
        self.assertLess(
            self.job.index(self.worker), self.job.index('touch "$ATTEMPT/verified"')
        )

    def test_scope(self):
        for flags in (
            ["--candidate-phases"],
            ["--candidate-smoke"],
            ["--matched-screen"],
            ["--placement-only"],
            ["--profile"],
            ["--stack-loop"],
            ["--seeds", "1"],
            ["--shared-readinto"],
            ["--expandable"],
            ["--pairs", "2"],
            ["--experiment", "stack-loop"],
            ["--experiment", "loss-compile"],
            ["--shared-prefetch", "12"],
            ["--turbo-runtime", "8181"],
            ["--candidate-backend", "native"],
            ["--crop", "640"],
            ["--node", "worker-1", "--per-node", "8"],
            ["--per-node", "8"],
            ["--node", "worker-1,worker-1"],
            ["--node", "auto,worker-2"],
            ["--parent-job", "8051", "--audit-job", "8050"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        for change in (
            dict(nodes=1, per_node=8),
            dict(stop=244),
            dict(pairs=1),
            dict(observe=True),
            dict(expected_calls=[]),
            dict(patch_sha256="0" * 64),
            dict(phase_probe_reference="other"),
            dict(profiles=[]),
            dict(stack_loop=True),
            dict(jobs=self.plan["jobs"] * 2),
            dict(jobs=[["candidate", "candidate-placement", "markers"]]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_stack_placement(self.plan | change)
        with self.assertRaises(ValueError):
            rerun.validate_phase_probe(self.plan)

    def test_preflight(self):
        result = self.queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            "candidate candidate-placement off turbo 768 0 232 238 400 2 4 0 42 1 0",
        )
        for change in (
            dict(PARENT="other"),
            dict(RUNTIME="8181"),
            dict(AUDIT_768="wrong/audit-8050"),
            dict(OF3_PROBE_REFERENCE="other"),
        ):
            with self.subTest(change=change):
                self.assertNotEqual(self.queue(**change).returncode, 0)
        for path, before, after in (
            ("candidate.patch", "diff --git", "changed"),
            ("candidate/src/scripts/openbind/dispatch.py", "import json", "import io"),
            ("plan.json", '"stop": 400', '"stop": 244'),
        ):
            with self.subTest(path=path), replaced(self.root / path, before, after):
                self.assertNotEqual(self.queue().returncode, 0)

    def test_reference(self):
        ref = self.stage / rerun.PHASE_PROBE_REFERENCE
        parent = self.stage / "runs" / self.env["PARENT"]
        for path in (ref, parent, ref.parents[1] / "preflight", self.stage / "env"):
            path.mkdir(parents=True)
        (ref.parents[1] / "preflight/core").write_bytes(
            (self.root / "candidate/preflight/core").read_bytes()
        )
        write(ref / "verified.json", dict(global_step=400, next_epoch=2))
        write(parent / "verified.json", dict(sha256="a" * 64))
        (ref / "inputs.sha256").write_text("a" * 64 + "  last.ckpt\n")
        for folder in (ref, self.stage / "env"):
            (folder / "runtime-8399.sha256").write_text("b" * 64)
        script = rerun.graph_probe_check(self.plan)
        result = self.shell(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        with replaced(ref / "inputs.sha256", "a" * 64, "c" * 64):
            result = self.shell(script)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("9310", result.stderr)

    def test_worker(self):
        result = self.shell(self.worker)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(
            self.shell(self.worker, SLURM_JOB_NUM_NODES="1").returncode, 0
        )
        for path, before, after in (
            ("dispatch.json", "468", "467"),
            ("dispatch.json", "360", "359"),
            ("dispatch.json", "32", "31"),
            ("chunk-00007.json", '"step": 400', '"step": 399'),
            ("chunk-00007.json", '"graphs": 1', '"graphs": 2'),
        ):
            with self.subTest(path=path), replaced(self.run_dir / path, before, after):
                self.assertNotEqual(self.shell(self.worker).returncode, 0)
