"""Narrow CLI and source contract for the 768 optimizer timing trial."""

import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import dashboard, rerun


class StackScreen(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--experiment",
        "stack-loop",
        "--matched-screen",
        "--seeds",
        "5",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        "worker-4",
    ]

    @classmethod
    def setUpClass(cls):
        out = subprocess.run(cls.command, capture_output=True, text=True, check=True)
        cls.plan, _ = json.JSONDecoder().raw_decode(out.stdout)
        cls.stdout = out.stdout

    def test_rehearsal(self):
        rerun.validate_stack_screen(self.plan)
        self.assertIn("candidate candidate-1 100", self.stdout)
        self.assertIn("baseline turbo-1 101", self.stdout)
        self.assertIn("baseline native-1 102", self.stdout)
        self.assertIn("analysis quality 104", self.stdout)
        self.assertEqual(self.plan["changes"], rerun.STACK_LOOP_CHANGES)
        self.assertEqual(
            self.plan["expected_calls"],
            [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL],
        )
        for fn in (rerun.validate_stack_loop, rerun.validate_phase_probe):
            with self.assertRaises(ValueError):
                fn(self.plan)

    def test_replay_contract(self):
        replay = shlex.split(dashboard.replay(self.plan))
        self.assertEqual(replay[-1], "--submit")
        dry = [sys.executable, "-B", str(rerun.HERE / "rerun.py"), *replay[2:-1]]
        self.assertNotIn("--submit", dry)
        output = subprocess.run(dry, capture_output=True, text=True, check=True)
        plan, _ = json.JSONDecoder().raw_decode(output.stdout)
        self.assertEqual(self.plan, plan)

    def test_reject_changed_plan(self):
        p = self.plan
        for field, value in (
            ("seeds", [0, True, 2, 3, 4]),
            ("nodes", 2),
            ("per_node", 4),
            ("pairs", 3),
            ("crop", 640),
            ("stack_loop", True),
            ("observe", False),
            ("jobs", p["jobs"][:2]),
            ("expected_calls", p["expected_calls"][:2]),
            ("chunk_dispatch_sha256", rerun.STACK_HOOKS),
            ("train_seed", 43),
            ("manifests", {**p["manifests"], "baseline/core": rerun.PHASE_CORE}),
            ("manifests", {**p["manifests"], "candidate/core": rerun.STACK_LOOP_CORE}),
            ("patch_sha256", rerun.STACK_LOOP_PATCH),
            ("observation_hashes", False),
            ("curve_exports", False),
        ):
            with self.subTest(field), self.assertRaises(ValueError):
                rerun.validate_stack_screen({**deepcopy(p), field: value})

    def test_reject_unmatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            for change in (
                {"seeds": 1},
                {"pairs": 2},
                {"matched_screen": False},
                {"stack_loop": True},
                {"candidate_phases": True},
                {"shared_prefetch": 12},
                {"candidate_name": "stack-compile"},
                {"expected": [rerun.CLIP_CALL]},
            ):
                kw = dict(
                    case="suite",
                    ref=rerun.BASE,
                    pairs=1,
                    crop=768,
                    seeds=5,
                    candidate="turbo",
                    turbo_runtime=8399,
                    experiment="stack-loop",
                    matched_screen=True,
                    shared_prefetch=8,
                )
                with self.subTest(change), self.assertRaises(ValueError):
                    rerun.prepare(Path(tmp), **(kw | change))
            self.assertFalse(list(Path(tmp).iterdir()))
