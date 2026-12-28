"""Dry two runs on the same decoder. The scheduler is always simulated."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import graph_depth, rerun, zip_compare, zip_receive
from scripts.openbind.profiling.test_graph_depth import replaced, write


class ZipReceiveRunTest(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "S01",
        "--pairs",
        "1",
        "--zip-wide-12",
        "--zip-receiver-pair",
        "--node",
        "worker-1",
    ]

    @classmethod
    def setUpClass(cls):
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            turbo_runtime=8399,
            zip_wide_12=True,
            zip_receiver_pair=True,
        )
        cls.plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", cls.plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        cls.src = root / "candidate/src"
        cls.tools = cls.src / "scripts/openbind/profiling"
        cls.queue = (
            (root / "run_pair.sh")
            .read_text()
            .split("<<'PY' > submission/queue\n")[1]
            .split("\nPY\n")[0]
        )

    def test_cli(self):
        result = subprocess.run(
            self.command, capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        zip_receive.validate_plan(plan)
        with self.assertRaises(ValueError):
            zip_compare.validate_plan(plan)
        self.assertEqual(
            plan["jobs"],
            [["candidate", "clean-1", "off"], ["candidate", "clean-2", "off"]],
        )
        self.assertTrue(plan["receiver_pair_384"])
        self.assertEqual(plan["receiver_sha256"], rerun.ZIP_RECEIVER_SHA256)
        self.assertEqual(plan["zip_parity_sha256"], zip_compare.WIDE_SHA)
        self.assertEqual(plan["expected_calls"], [graph_depth.CLIP, graph_depth.GRAPH])

    def test_staged_sources_and_imports(self):
        graph_depth.sources(self.root, self.plan)
        for side in ("baseline", "candidate"):
            src = self.root / side / "src"
            self.assertEqual(
                self.plan["manifests"][f"{side}/core"], graph_depth.CORE["candidate"]
            )
            zip_compare.check_helpers(src, "zip-wide-12")
            for name, digest in (
                ("queue_thread.py", rerun.ZIP_RECEIVER_SHA256),
                ("receive_rank.py", rerun.RECEIVE_RANK_SHA256),
                ("zip_receive_rank.py", rerun.ZIP_RECEIVE_RANK_SHA256),
            ):
                self.assertEqual(
                    rerun.sha(src / "scripts/openbind/profiling" / name), digest
                )
        self.assertEqual(
            rerun.sha(rerun.HERE / "queue_thread.py"), rerun.RECEIVER_SHA256
        )
        self.assertNotEqual(rerun.RECEIVER_SHA256, rerun.ZIP_RECEIVER_SHA256)
        script = """
from scripts.openbind.profiling import receiver_pair, stack_placement
from scripts.openbind.profiling import zip_receive, zip_receive_rank
from scripts.openbind.profiling import queue_thread, receive_rank, rerun, zip_worker
from pathlib import Path
import json
plan = json.loads(Path("plan.json").read_bytes())
zip_receive.validate_plan(plan)
assert rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
"""
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-"],
            input=script,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_two_clean_attempts(self):
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text().splitlines(),
            ["candidate clean-1 100", "candidate clean-2 101"],
        )
        self.assertFalse((self.root / "baseline/plan").exists())
        self.assertFalse((submission / "profiles").exists())
        commands = (submission / "commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        for i, command in enumerate(commands, 1):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn(
                "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 00:45:00 -w dry", command
            )
            ledger = self.root / "candidate/plan" / f"clean-{i}"
            attempt = Path(ledger.read_text().strip())
            self.assertEqual(
                (attempt / "config").read_text().strip(), "cueq 384 off 232 238 400 0"
            )
            job = (attempt / "job").read_text()
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/zip_receive_rank.py"),
                1,
            )
            self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
            self.assertNotIn("tools/rank.sh", job)
            check = "python -m scripts.openbind.profiling.zip_receive "
            self.assertLess(job.index("check_audit.py"), job.index(check))
            self.assertLess(job.index(check), job.index('touch "$ATTEMPT/verified"'))
            self.assertNotIn("partial-verified", job)

    def test_launcher_guard(self):
        # Run just the worker entry-point rewrite, never the scheduler.
        source = (self.tools / "launch.sh").read_text()
        guard = (
            "if [[ -e $tools/zip_receive_rank.py "
            "&& ! -e $tools/zip_suffix_gc_rank.py ]]; then"
        )
        self.assertEqual(source.splitlines().count(guard), 1)
        start = source.index(guard)
        # Keep the nested GC entry-point branches inside the receiver guard.
        snippet = source[start : source.index("\nelif [[", start)] + "\nfi\n"
        self.assertNotIn("sbatch", snippet)
        pilot = (self.tools.parent / "pilot.sbatch").read_text()

        def check(key, original=pilot, **changes):
            with tempfile.TemporaryDirectory() as tmp:
                job = Path(tmp) / "job"
                job.write_text(original)
                env = dict(
                    PATH=os.environ["PATH"],
                    attempt=tmp,
                    tools=str(self.tools),
                    C=str(self.root / "candidate"),
                    PAIR_ROOT=str(self.root),
                    OF3_NODES="1",
                    OF3_PER_NODE="8",
                    OF3_AUDIT_RANKS="8",
                    OF3_SHARED_GRAPH_LOOP="1",
                    OF3_TRAIN_SEED="42",
                    OF3_OBSERVE=str(self.root / "observations" / f"candidate-{key}"),
                    mode="off",
                    arm="cueq",
                    crop="384",
                    FIRST="232",
                    LAST="238",
                    DETAIL_RANK="0",
                    STOP="400",
                    RUN_KEY=key,
                    node="worker-1",
                )
                result = subprocess.run(
                    ["bash", "--noprofile", "--norc", "-euc", snippet],
                    env=env | changes,
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0:
                    self.assertEqual(
                        job.read_text().count(
                            "exec python scripts/openbind/profiling/zip_receive_rank.py"
                        ),
                        1,
                    )
                return result.returncode

        self.assertEqual(check("clean-1"), 0)
        self.assertEqual(check("clean-2", AFTER_OK="100"), 0)
        self.assertNotEqual(check("clean-2"), 0)
        self.assertNotEqual(check("clean-3", AFTER_OK="100"), 0)
        for changed in (
            dict(AFTER_OK="100"),
            dict(C=str(self.root / "baseline")),
            dict(OF3_OBSERVE="other"),
            dict(OF3_SHARED_GRAPH_LOOP="0"),
            dict(STOP="244"),
            dict(OF3_REPLAY="other"),
            dict(OF3_NODES="2"),
            dict(original=pilot * 2),
            dict(original=""),
        ):
            with self.subTest(fields=list(changed)):
                self.assertNotEqual(check("clean-1", **changed), 0)

    def test_before_submission(self):
        def run(**values):
            return subprocess.run(
                [sys.executable, "-B", "-"],
                input=self.queue,
                env=dict(
                    PATH=os.environ["PATH"],
                    STAGE=str(self.root.parent),
                    PARENT="parent-cueq-384-8051",
                    RUNTIME="8399",
                    AUDIT_384="audit-8047",
                )
                | values,
                cwd=self.root,
                capture_output=True,
                text=True,
            )

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                f"candidate clean-{i} off cueq 384 0 232 238 400 1 8 0 42 1 0"
                for i in (1, 2)
            ],
        )
        for update in (
            dict(PARENT="wrong"),
            dict(RUNTIME="123"),
            dict(AUDIT_384="wrong"),
        ):
            with self.subTest(update=update):
                self.assertNotEqual(run(**update).returncode, 0)
        for path, old, new in (
            (self.root / "plan.json", "clean-2", "clean-3"),
            (
                self.root / "plan.json",
                '"candidate", "clean-1"',
                '"baseline", "clean-1"',
            ),
            (
                self.root / "plan.json",
                '"receiver_pair_384": true',
                '"receiver_pair_384": false',
            ),
            (
                self.tools / "queue_thread.py",
                "prefetch_factor == 12",
                "prefetch_factor == 8",
            ),
            (
                self.tools / "zip_worker.py",
                "prefetch_factor == 12",
                "prefetch_factor == 8",
            ),
            (self.tools / "zip_receive_rank.py", "clean-2", "clean-3"),
            (self.src / zip_compare.WIDE_PROOF, "9330", "9331"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.assertNotEqual(run().returncode, 0)

    def test_invalid_cli(self):
        for flags in (
            ["--pairs", "3"],
            ["--zip-stream"],
            ["--threaded-receive"],
            ["--receiver-pair"],
            ["--stack-placement"],
            ["--shared-graph-loop"],
            ["--reference-prefetch", "8"],
            ["--shared-readinto"],
            ["--experiment", "prefetch-12"],
            ["--turbo-runtime", "8181"],
            ["--train-seed", "43"],
            ["--node", "worker-1,worker-2"],
            ["--per-node", "4"],
            ["--candidate-smoke"],
            ["--seeds", "1"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        for mode in ([], ["--zip-stream"]):
            command = self.command.copy()
            command.remove("--zip-wide-12")
            result = subprocess.run([*command, *mode], capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_legacy_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root, "S01", rerun.BASE, 3, turbo_runtime=8399, zip_wide_12=True
            )
            plan.update(nodes=1, per_node=8, train_seed=42)
            zip_compare.validate_plan(plan)
            self.assertNotIn("receiver_sha256", plan)
            self.assertNotIn("receiver_pair_384", plan)
            self.assertEqual(plan["jobs"], graph_depth.JOBS)
            self.assertFalse(
                (
                    root / "candidate/src/scripts/openbind/profiling/queue_thread.py"
                ).exists()
            )
            write(root / "plan.json", plan)
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                capture_output=True,
                check=True,
            )
            self.assertEqual(
                len((root / "submission/commands").read_text().splitlines()), 6
            )


if __name__ == "__main__":
    unittest.main()
