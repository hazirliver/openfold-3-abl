"""Verify the scope of the 768-token memory diagnostic without a cluster."""

import json
import subprocess
import sys
import unittest

from scripts.openbind.profiling import rerun


class MemoryRunTest(unittest.TestCase):
    def command(self, *overrides):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(rerun.HERE / "rerun.py"),
                "--reduce-memory",
                "--candidate-backend",
                "cueq",
                "--turbo-runtime",
                "8399",
                "--crop",
                "768",
                "--per-node",
                "4",
                "--node",
                "worker-0,worker-1",
                "--experiment",
                "prefetch-8",
                *overrides,
            ],
            capture_output=True,
            text=True,
        )

    def test_rehearsal(self):
        result = self.command()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertTrue(plan["reduce_memory"])
        self.assertEqual(plan["stop"], 205)
        self.assertEqual((plan["nodes"], plan["per_node"]), (2, 4))
        self.assertEqual(plan["backend"], "cueq")
        self.assertNotIn("profiles", plan)
        self.assertIn("candidate candidate-smoke 100", result.stdout)
        self.assertNotIn("baseline native-1", result.stdout)

    def test_wrong_configuration(self):
        for args in (
            ["--candidate-backend", "native"],
            ["--release-first"],
            ["--experiment", "grad-loop"],
            ["--turbo-runtime", "8017"],
            ["--node", "worker-0"],
            ["--node", "auto", "--per-node", "8"],
            ["--node", "worker-1,worker-1"],
            ["--per-node", "8"],
            ["--crop", "384"],
            ["--train-seed", "43"],
            ["--pairs", "2"],
            ["--expandable"],
            ["--profile"],
            ["--matched-screen"],
        ):
            with self.subTest(args):
                result = self.command(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Local rehearsal", result.stdout)

    def test_single_node_rehearsal(self):
        result = self.command("--node", "worker-0", "--per-node", "8")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertTrue(plan["reduce_memory"])
        self.assertEqual((plan["nodes"], plan["per_node"], plan["stop"]), (1, 8, 205))

    def test_native_single_node(self):
        result = self.command(
            "--node", "worker-0", "--per-node", "8", "--candidate-backend", "native"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan["backend"], "native")
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])

    def test_native_guard(self):
        result = self.command("--candidate-backend", "native", "--release-first")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertTrue(plan["release_first"] and plan["reduce_memory"])
        self.assertEqual((plan["nodes"], plan["per_node"], plan["stop"]), (2, 4, 205))
