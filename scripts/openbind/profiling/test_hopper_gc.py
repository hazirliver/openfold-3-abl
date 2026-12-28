"""Export and diagnose a synthetic trainer GC pause and check archived proxies."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import hopper_gc as analysis
from scripts.openbind.profiling import hopper_markers as markers
from scripts.openbind.profiling import hopper_queue, rerun
from scripts.openbind.profiling.test_hopper_markers import ROOT, events, fixture, write

GRAPH = "openfold3.core.model.structure.diffusion_module:_TokenReplay.run"
CLIP = "openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale"
SECOND = 10**9


def instrument(root):
    candidate = root / "candidate"
    candidate.mkdir()
    attempt, run = fixture(candidate)
    write(
        root / "plan.json",
        dict(
            measure_gc=True,
            case="candidate-markers",
            jobs=[["candidate", "candidate-markers", "markers"]],
            experiment="graph-loop",
            shared_prefetch=8,
            shared_readinto=True,
            loader_sha256=rerun.READER_LOADERS[8],
            reader_sha256=rerun.READER_SHA256,
            turbo_runtime=8399,
            candidate_backend="cueq",
            crop=384,
            expected_calls=[GRAPH, CLIP],
        ),
    )
    dispatch = run / "dispatch.json"
    write(dispatch, {**markers.read(dispatch), GRAPH: 20, CLIP: 1})
    for rank in markers.RANKS:
        directory = attempt / f"rank-{rank}"
        trainer = directory / "trainer.jsonl"
        lines = [
            dict(rank=rank, step=s, phase="boundary", time=s * SECOND)
            for s in range(201, 220)
        ]
        rows = [json.loads(line) for line in trainer.read_text().splitlines()]
        # A single 720 ms trunk against a 50 ms median, including 680 ms GC.
        # The latest rank changes when this pause is removed.
        if rank == 7:
            zero = 220 * SECOND
            t = 0
            for name in markers.PHASES:
                dt = {"run_trunk": 720, "wait": 57}.get(name, 20)
                for row in rows:
                    if row["step"] != 221:
                        continue
                    if row["phase"] == name:
                        row.update(start=zero + t * 10**6, end=zero + (t + dt) * 10**6)
                    if name == "_sync_and_average_grads" and row["phase"] == "reduce":
                        for key in ("start", "end"):
                            row[key] += (t - 457) * 10**6
                t += dt
        events(trainer, lines + rows)
        captured = [
            dict(
                rank=rank,
                step=201,
                start=200 * SECOND + 100,
                end=200 * SECOND + 200,
                cpu=130,
                generation=0,
                collected=12345,
                uncollectable=0,
            ),
        ]
        if rank == 7:
            captured.append(
                dict(
                    rank=rank,
                    step=221,
                    start=zero + 126 * 10**6,
                    end=zero + 806 * 10**6,
                    cpu=720 * 10**6,
                    generation=2,
                    collected=10,
                    uncollectable=0,
                )
            )
        captured.append(
            dict(
                rank=rank,
                step=222,
                start=221 * SECOND + 50,
                end=221 * SECOND + 150,
                cpu=125,
                generation=1,
                collected=0,
                uncollectable=1,
            )
        )
        write(
            directory / "gc.json",
            dict(
                rank=rank,
                first=201,
                last=400,
                start=200 * SECOND,
                end=400 * SECOND,
                boundaries=[s * SECOND for s in range(201, 401)],
                events=captured,
                capacity=500,
                count=len(captured),
            ),
        )
    return attempt, dispatch


def export(attempt, src=ROOT):
    return subprocess.run(
        [sys.executable, "-B", "-", attempt],
        input=Path(markers.__file__).read_text(),
        capture_output=True,
        text=True,
        cwd=attempt.parent,
        env={**os.environ, "PYTHONPATH": str(src)},
    )


class GCMarkersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.attempt, cls.dispatch = instrument(cls.root)
        result = export(cls.attempt)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.report = json.loads(result.stdout)

    def test_timed_relative_export(self):
        text = json.dumps(self.report)
        for value in ("private", str(self.root), "220126000000", "12345", "boundaries"):
            self.assertNotIn(value, text)
        timeline = self.report["timeline"]
        self.assertEqual(timeline["221"]["ranks"][7]["gc"], [[126, 806, 720, 2, 10, 0]])
        self.assertEqual(
            timeline["222"]["ranks"][0]["gc"], [[0.00005, 0.00015, 0.000125, 1, 0, 1]]
        )
        g0, g1, g2 = self.report["summary"]["gc"]["generations"]
        self.assertEqual(g0["count"], 0)
        self.assertEqual(g1["wall_ms"], 0.0008)
        self.assertEqual(g2["cpu_ms"], 720)

    def test_overlap_migration_and_cli(self):
        path = self.root / "private-report.json"
        write(path, self.report)
        result = subprocess.run(
            [sys.executable, "-B", analysis.__file__, path],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotIn("private", result.stdout)
        self.assertIn("| run_trunk | 1 | 1 | 0.670 | 0.670 |", result.stdout)
        self.assertIn("1/1 flagged phases", result.stdout)
        self.assertIn("| All shared | 3.72 | 2.56 | 1/180 |", result.stdout)
        path.write_text("private")
        failed = subprocess.run(
            [sys.executable, "-B", analysis.__file__, path],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertNotIn("private", failed.stderr)

    def test_window_and_dispatch_checks(self):
        receipt = self.attempt / "rank-3/gc.json"
        for path, mutate in (
            (receipt, lambda row: row["boundaries"].__setitem__(0, 201 * SECOND + 1)),
            (receipt, lambda row: row.update(rank=7)),
            (receipt, lambda row: row.update(count=1)),
            (self.dispatch, lambda row: row.update({GRAPH: 19})),
            (self.root / "plan.json", lambda row: row.update(measure_gc=False)),
        ):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                changed = json.loads(original)
                mutate(changed)
                path.write_text(json.dumps(changed))
                try:
                    with self.assertRaises(ValueError):
                        markers.report(self.attempt)
                finally:
                    path.write_bytes(original)

    def test_legacy_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt, _ = fixture(root)
            src = root / "src"
            for name in (
                "scripts/openbind/profiling/timeline.py",
                "scripts/openbind/summarize.py",
            ):
                (src / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, src / name)
            result = export(attempt, src)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("gc", json.loads(result.stdout)["summary"])

    def test_relative_evidence(self):
        for index, value in ((0, -1), (1, 1234), (2, -1), (3, True), (4, 11)):
            report = deepcopy(self.report)
            report["timeline"]["221"]["ranks"][7]["gc"][0][index] = value
            with self.assertRaises(ValueError):
                analysis.render(report)

    def test_service_and_refill(self):
        timeline = self.report["timeline"]
        for depth in (8, 12):
            baseline = hopper_queue.simulate(timeline, depth, reference_depth=8)

            def model(pre, post, depth=depth):
                return analysis.queued(timeline, [[(pre, post)] * 8] * 180, 1, depth)

            # All workers finish after the request. Pre-wait savings vanish.
            self.assertEqual(model(1, 0), baseline)
            self.assertEqual(
                model(0, 1),
                hopper_queue.simulate(timeline, depth, reference_depth=8, before_ms=1),
            )

    def test_prior_proxy(self):
        path = ROOT / "docs/research/profiling/hopper-20261225/msa-readinto-ipc.json"
        if not path.exists():
            self.skipTest("Archived markers unavailable")
        timeline = markers.read(path)["timeline"]
        counts, gaps, _, _, excess, _ = analysis.anomalies(timeline)
        self.assertEqual(sum(v[0] for v in counts.values()), 86)
        self.assertEqual(sum(13 <= g <= 15 for g in gaps), 65)
        self.assertAlmostEqual(analysis.raw(timeline, excess, 1)[1], 100.03, places=2)
        for depth, estimate in ((8, 49.47), (12, 89.30)):
            baseline = hopper_queue.simulate(timeline, depth, reference_depth=8)
            self.assertAlmostEqual(
                analysis.queued(timeline, excess, 1, depth) - baseline,
                estimate,
                places=2,
            )


if __name__ == "__main__":
    unittest.main()
