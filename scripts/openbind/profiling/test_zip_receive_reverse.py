"""Receiver-first dry launch and role-ordered synthetic results, without Slurm."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import graph_depth, rerun, zip_compare, zip_receive
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_receive import arm
from scripts.openbind.profiling.zip_receive_rank import role


class ReceiverFirstTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("synthetic")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        root = cls.root = stage / "profiling/private"
        root.mkdir(parents=True)
        cls.plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            zip_wide_12=True,
            zip_receiver_pair=True,
            receiver_first=True,
            turbo_runtime=8399,
        )
        cls.plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", cls.plan)
        cls.dry = shutil.copytree(root, stage / "dry", copy_function=os.link)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=cls.dry, check=True, capture_output=True
        )
        (root / "submission").mkdir()
        cls.ledger = root / "submission/ids"
        cls.ledger.write_text("candidate clean-2 95001\ncandidate clean-1 95002\n")
        cls.receive = arm(root, "clean-2", 95001, 4)
        cls.sync = arm(root, "clean-1", 95002, 5)

    def test_cli(self):
        cli = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--receiver-first",
        ]
        flags = [
            "--zip-wide-12",
            "--zip-receiver-pair",
            "--pairs",
            "1",
            "--node",
            "worker-2",
        ]
        result = subprocess.run(cli + flags, capture_output=True, text=True, check=True)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertIn("candidate clean-2 100\ncandidate clean-1 101", result.stdout)
        self.assertIn("Local rehearsal only", result.stdout)
        for wrong in (
            flags[1:],
            ["--zip-wide-12", "--node", "worker-2"],
            ["--zip-wide-12", "--zip-index-pair", "--node", "worker-2"],
            flags + ["--pairs", "3"],
            flags + ["--node", "worker-1,worker-2"],
            flags + ["--node", "auto"],
            flags + ["--turbo-smoke"],
            flags + ["--zip-norm-pair"],
            flags + ["--receiver-pair"],
            flags + ["--train-seed", "43"],
        ):
            with self.subTest(wrong=wrong):
                result = subprocess.run(cli + wrong, capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        with self.assertRaises(ValueError):
            rerun.prepare(
                self.root,
                "S01",
                rerun.BASE,
                3,
                zip_wide_12=True,
                receiver_first=True,
                turbo_runtime=8399,
            )

    def test_only_order_changes(self):
        plan = self.plan
        self.assertIs(plan["receiver_first"], True)
        self.assertEqual(plan["jobs"], zip_receive.JOBS[::-1])
        self.assertEqual(zip_receive.validate_plan(plan).depth, 12)
        self.assertEqual(plan["receiver_sha256"], rerun.ZIP_RECEIVER_SHA256)
        graph_depth.sources(self.root, plan)
        ordinary = dict(plan, jobs=zip_receive.JOBS)
        del ordinary["receiver_first"]
        zip_receive.validate_plan(ordinary)
        with self.assertRaises(ValueError):
            zip_compare.validate_plan(plan)
        for invalid in (
            ordinary | dict(receiver_first=False),
            ordinary | dict(jobs=plan["jobs"]),
            plan | dict(jobs=zip_receive.JOBS),
            plan | dict(receiver_first=1),
            plan | dict(receiver_first="true"),
            plan | dict(jobs=[plan["jobs"][0]] * 2),
            plan | dict(index_pair_384=True),
            plan | dict(receiver_pair_384=False),
            plan | dict(receiver_sha256=rerun.RECEIVER_SHA256),
        ):
            with self.subTest(order=invalid.get("jobs")), self.assertRaises(ValueError):
                zip_receive.validate_plan(invalid)

    def test_original_rank_hash_is_sync_first_only(self):
        # Isolate the archived entry-point check after manifest validation.
        actual = rerun.sha
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        old = "51357e724f94e62ff0cfb58be26ab6f15477798c25504b936c38fac8fc5f2158"

        def archived(path):
            if path == tools / "zip_receive_rank.py":
                return old
            if path.name == "queue_thread.py":
                return actual(tools / path.name)
            return actual(path)

        ordinary = dict(self.plan, jobs=zip_receive.JOBS)
        del ordinary["receiver_first"]
        with (
            patch.object(graph_depth, "sources"),
            patch.object(rerun, "sha", archived),
        ):
            with self.assertRaisesRegex(ValueError, "receiver tools"):
                zip_receive._stage(self.root)
            with patch.object(graph_depth, "read", return_value=ordinary):
                self.assertEqual(zip_receive._stage(self.root)[0], ordinary)

    def test_dependency_and_entry(self):
        folder = self.dry / "submission"
        self.assertEqual(
            (folder / "ids").read_text().splitlines(),
            ["candidate clean-2 100", "candidate clean-1 101"],
        )
        self.assertFalse((folder / "profiles").exists())
        self.assertFalse((self.dry / "baseline/plan").exists())
        commands = (folder / "commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        for i, key in enumerate(("clean-2", "clean-1")):
            directory = self.dry / "candidate"
            attempt = Path((directory / "plan" / key).read_text().strip())
            self.assertEqual((attempt / "id").read_text().strip(), str(100 + i))
            self.assertIn("-N1 -n8 --ntasks-per-node=8", commands[i])
            self.assertIn("-t 00:45:00 -w dry", commands[i])
            job = (attempt / "job").read_text()
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/zip_receive_rank.py"),
                1,
            )
            self.assertIn("python -m scripts.openbind.profiling.zip_receive ", job)
            env = dict(
                PAIR_ROOT=str(self.dry),
                C=str(directory),
                ATTEMPT=str(attempt),
                MODE="off",
                RUN_KEY=key,
                STOP="400",
                OF3_SHARED_GRAPH_LOOP="1",
                OF3_TRIANGLE_BACKEND="cueq",
                OF3_OBSERVE=str(self.dry / "observations" / f"candidate-{key}"),
            )
            self.assertEqual(
                role(env, self.plan), ("candidate-receive", "candidate-sync")[i]
            )
            with self.assertRaises(ValueError):
                role(env, self.plan | dict(receiver_first=False))

        # Exercise just the guard from the staged launcher, without sbatch.
        src = self.root / "candidate/src"
        launcher = (src / "scripts/openbind/profiling/launch.sh").read_text()
        guard = launcher.split("<<'ZIP_ORDER'\n")[1].split("\nZIP_ORDER\n")[0]
        for key, after, ok in (
            ("clean-2", "", True),
            ("clean-1", "100", True),
            ("clean-2", "100", False),
            ("clean-1", "", False),
            ("clean-1", "0", False),
            ("clean-3", "100", False),
        ):
            with self.subTest(key=key, after=after):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-S",
                        "-",
                        src,
                        self.root / "plan.json",
                        key,
                        after,
                    ],
                    input=guard,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode == 0, ok, result.stderr)

    def extract(self, sync=95002, receive=95001):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", str(sync), str(receive)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(zip_receive.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_ledger_is_submission_order_but_arguments_are_roles(self):
        out = self.extract()
        self.assertEqual(out.returncode, 0, out.stderr)
        row = json.loads(out.stdout)
        self.assertEqual(row["sync"]["job"], 95002)
        self.assertNotIn("receiver", row["sync"])
        self.assertEqual(row["receive"]["job"], 95001)
        self.assertEqual(row["receive"]["receiver"]["timed"]["deliveries"], 1440)
        self.assertEqual(row["comparison"]["throughput_pct"], 25)
        self.assertEqual(row["comparison"]["worst_step"], 227)
        self.assertNotEqual(self.extract(95001, 95002).returncode, 0)
        with replaced(
            self.ledger,
            self.ledger.read_text(),
            "candidate clean-1 95002\ncandidate clean-2 95001\n",
        ):
            invalid = self.extract()
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, "")
            self.assertNotIn(str(self.root), invalid.stderr)
