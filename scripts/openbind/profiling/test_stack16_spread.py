"""Synthetic clocks and anonymized 16-rank continuation checks."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, stack16
from scripts.openbind.profiling import stack16_spread as spread
from scripts.openbind.profiling import test_zip16_stage as staged
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_observations import sample
from scripts.openbind.profiling.test_stack16 import (
    campaign_fixture,
    lines,
    stage_fixture,
)
from scripts.openbind.summarize import load_run


def sensors(run):
    root = run.parents[2]
    write(
        root / "plan.json",
        dict(
            case="suite",
            crop=384,
            nodes=2,
            per_node=8,
            train_seed=42,
            experiment="prefetch-8",
            candidate_backend="cueq",
            turbo_runtime=8399,
            parent_job=8433,
            audit_job=8431,
            observe=1,
            jobs=[["candidate", "candidate-1", "off"]],
        ),
    )
    dest = root / "observations/candidate-1"
    dest.mkdir(parents=True)
    for r in spread.RANKS:
        offset = 100000 * r
        write(
            dest / f"gpu-{r:05d}.json",
            dict(
                rank=r,
                node=r // 8,
                local=r % 8,
                device=f"{r:064x}",
                job="9007",
                bounds=[[200 + i, offset + 5 * i] for i in range(201)],
                # Exactly on both edges. The last sample is outside the window.
                samples=[
                    dict(
                        sample(t),
                        t=offset + t,
                        gpu=20 if not r else 100,
                        watts=(199, 200, 629, 630)[(t // 5) % 4],
                    )
                    for t in range(0, 1001, 5)
                ],
            ),
        )
    return dest


class TestStaged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = Path(tmp.name).resolve()
        cls.ref = stage_fixture(stage)
        cls.dest = sensors(cls.ref)
        _, _, prior = campaign_fixture(stage, 9410)
        cls.root, _, cls.clean_run = campaign_fixture(stage, 9411, prior)

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "9411"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(spread.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_clean(self):
        out = self.stdin()
        self.assertEqual(out.returncode, 0, out.stderr)
        for value in (
            "example",
            "private",
            "sha256",
            "speedup",
            str(self.root.parents[1]),
        ):
            self.assertNotIn(value, out.stdout)
        result = json.loads(out.stdout)
        self.assertEqual(result["receipt"], stack16.extract(self.root, 9411))
        self.assertEqual(result["shared_boards"], 0)
        self.assertEqual(result["reference"]["limit_recorded"], 0)
        self.assertEqual(result["candidate"]["limit_recorded"], 1)
        both = result["overall"]
        self.assertEqual(both["unique_minima"], 0)
        a, b = both["reference"], both["candidate"]
        self.assertEqual(a["samples"], 180 * 16)
        self.assertEqual(a["full_gpu"], 180 * 15)
        for k in ("under_200w", "at_least_630w"):
            self.assertEqual(a[f"fraction_{k}_given_full"], 0.25)
        self.assertEqual(a["all"]["counter_w"], 100)
        self.assertEqual(a["least"]["mean_inactive_s"], 4)
        self.assertEqual(a["median"]["mean_inactive_s"], 0)
        self.assertEqual(b["fixed_384_least"]["mean_inactive_s"], 0)
        self.assertEqual(b["all"]["counter_w"], 630)
        self.assertEqual(b["all"]["sampled_w"], 640)
        self.assertEqual(b["fraction_at_least_630w_given_full"], 1)
        self.assertEqual(b["least"], dict(rank_updates=0))
        self.assertEqual(result["by_recycles"][1]["reference_other"]["updates"], 171)

    def test_wrong_rank_clock_or_schedule(self):
        path = self.dest / "gpu-00000.json"
        for before, after in (
            ('"job": "9007"', '"job": "9008"'),
            ("[222, 110]", "[222, 111]"),
        ):
            with replaced(path, before, after), self.assertRaises(ValueError):
                spread.readings(self.ref, "candidate-1", {})
        with self.assertRaisesRegex(ValueError, "recycle"):
            spread.readings(self.ref, "candidate-1", {221: 0})

    def test_verifier_runs_and_fails_privately(self):
        path = self.clean_run / "verified.json"
        with replaced(path, '"global_step": 400', '"global_step": 399'):
            out = self.stdin()
        self.assertNotEqual(out.returncode, 0)
        self.assertFalse(out.stdout)
        self.assertIn("Spread check failed", out.stderr)
        self.assertNotIn(str(self.root), out.stderr)


class TestGroups(unittest.TestCase):
    def test_fixed_ranks_and_cycles(self):
        def simulated(start, alternate):
            rows = {}
            for s in spread.STEPS:
                low = 7 if alternate and s % 2 else 3
                for r in spread.RANKS:
                    rows[s, r] = dict(
                        seconds=9 if start <= s < start + 9 else 3,
                        gpu=10 if r == low else 90,
                        watts=320,
                        joules=900,
                        **dict.fromkeys(spread.COUNTS, 0),
                    )
            return rows

        cycles = {s: s % 4 for s in spread.STEPS}
        out = spread.compare(simulated(221, False), simulated(225, True), cycles)
        self.assertEqual(out["worst_overlap"], 5)
        top = out["reference_worst9"]
        self.assertEqual(top["unique_minima"], 9)
        self.assertEqual(top["same_least_active"], 4)
        self.assertEqual(top["reference"]["mean_max_rank_s"], 9)
        self.assertEqual(top["candidate"]["mean_max_rank_s"], 57 / 9)
        measured = top["candidate"]["fixed_384_least"]
        self.assertEqual(measured["mean_activity_pct"], 490 / 9)
        self.assertAlmostEqual(
            measured["weighted_activity_pct"], (33 * 90 + 24 * 10) / 57
        )
        self.assertNotIn("fraction_under_200w_given_full", top["candidate"])
        self.assertEqual(
            [r["reference_worst"]["updates"] for r in out["by_recycles"]], [2, 3, 2, 2]
        )


def archived(stage):
    """Give the original nine steps unique durations and distinct low ranks."""
    base = (stage / rerun.GRAPH_REFERENCE).parents[1]
    base.mkdir(parents=True)
    _, run = fixture(base, "candidate-1", "9007", 8, 16)
    obs = sensors(run)
    fixed = dict(spread.PRESELECTED)
    durations = {s: 14 - i for i, s in enumerate(fixed)}
    for rank in spread.RANKS:
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        events = list(map(json.loads, path.read_text().splitlines()))
        bounds, readings = [[200, 0]], [dict(sample(0), gpu=100)]
        for event in events[1:-2]:
            step = event["step"]
            length = event["seconds"] = durations.get(step, 5)
            t = bounds[-1][1]
            # The midpoint dip affects only this rank and step.
            for j in range(1, length + 1):
                low = j == length // 2 and rank == fixed.get(step)
                readings.append(dict(sample(t + j), gpu=0 if low else 100))
            bounds.append([step, t + length])
        events[-2]["timed_seconds"] = bounds[-1][1] - bounds[20][1]
        lines(path, events)
        path = obs / f"gpu-{rank:05d}.json"
        write(path, dict(spread.read(path), bounds=bounds, samples=readings))
    write(run / "summary.json", load_run(run)[0])


class TestZip(unittest.TestCase):
    def test_pinned_steps_in_order(self):
        docs = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        initial = spread.read(docs / "prefetch-8-4x4-spread.json")
        pairs = zip(
            initial["reference_worst_steps"],
            initial["reference_worst9"]["reference"]["least_active_ranks"],
            strict=True,
        )
        self.assertEqual(tuple(pairs), spread.PRESELECTED)
        other = spread.read(docs / "stack-compile-768-2x8-spread.json")
        self.assertEqual(
            tuple((r["step"], r["reference_least_rank"]) for r in other["fixed_steps"]),
            spread.PRESELECTED,
        )

    def test_zip_stdin_without_stack16(self):
        class Fixture(staged.Zip16StageTest):
            pass

        self.addCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        root = Fixture.root
        archived(root.parents[1])
        self.assertFalse(
            (root / "candidate/src/scripts/openbind/profiling/stack16.py").exists()
        )
        # Rank three was the original minimum on two of nine steps.
        path = Fixture.arms[1][2] / "gpu-00003.json"
        path.write_text(path.read_text().replace('"gpu": 100', '"gpu": 10'))
        command = [
            sys.executable,
            "-B",
            "-S",
            "-",
            "--zip-pair",
            *map(str, staged.JOBS),
        ]
        script = subprocess.check_output(
            [sys.executable, "-B", "-S", spread.__file__, "--emit-zip-reader"],
            text=True,
        )
        result = subprocess.run(
            command,
            cwd=root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=script,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private", result.stdout)
        out = json.loads(result.stdout)
        self.assertEqual(out["receipt"]["matched_samples"], 3200)
        self.assertEqual(out["same_rank_boards"], 16)
        self.assertEqual(out["reference_worst_steps"], list(range(221, 230)))
        fixed = out["preselected_9007"]
        self.assertEqual(fixed["reference_overlap"], 2)
        self.assertEqual(fixed["other171"]["updates"], 171)
        self.assertEqual(fixed["by_recycles"][1]["reference_worst"], fixed["worst9"])
        arm = fixed["worst9"]["candidate"]
        self.assertEqual(arm["same_as_9007"], 2)
        self.assertEqual(arm["fixed_384_least"]["mean_activity_pct"], 80)
        self.assertEqual(arm["least"]["mean_activity_pct"], 10)
        self.assertEqual(fixed["worst9"]["reference"]["same_as_9007"], 0)
        prior, _, _ = spread.readings(
            spread.reference(root.parents[1]), "candidate-1", {}
        )
        prior[351, 0]["gpu"] = 0
        with self.assertRaisesRegex(ValueError, "least-active rank"):
            spread.compare(prior, prior, dict.fromkeys(spread.STEPS, 1), prior)
