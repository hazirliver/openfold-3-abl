"""Run the full staged prefix reader on a synthetic five-update audit."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import graph_depth, rerun, suite, test_norm384_run
from scripts.openbind.profiling import zip_reuse_prepare as prepare
from scripts.openbind.profiling import zip_reuse_report as report
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_loop import optimizer
from scripts.openbind.profiling.test_stack_prefix import metrics
from scripts.openbind.profiling.test_zip_reuse_check import example


class Smoke(unittest.TestCase):
    check = test_norm384_run.GraphNormRun.check
    test_scope = test_norm384_run.GraphNormRun.test_scope
    CLI = [
        "--graph-reuse-smoke" if a == "--graph-norm-smoke" else a
        for a in test_norm384_run.GraphNormRun.CLI
    ]

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name).resolve()
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            experiment="graph-loop",
            candidate_name="graph-loop",
            candidate="cueq",
            expected=(graph_depth.CLIP, graph_depth.GRAPH),
            shared_prefetch=12,
            shared_readinto=True,
            turbo_runtime=8399,
        )
        plan.update(
            case="candidate-smoke",
            jobs=[["candidate", "candidate-smoke", "markers"]],
            backend="cueq",
            train_seed=42,
            first=203,
            last=203,
            stop=205,
            nodes=1,
            per_node=8,
        )
        for name in ("arms", "pairs", "seeds"):
            plan.pop(name, None)
        prepare.adapt(root, plan)
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-smoke").read_text().strip()
        )
        run = cls.run_dir = root / "candidate/runs/compare-cueq-384-100"
        ref = cls.ref = root / "runs/compare-cueq-384-8053"
        audit = cls.audit = root / "audit-8047"
        for path in (run / "metrics", ref / "metrics", audit):
            path.mkdir(parents=True)
        write(run / "dispatch.json", test_norm384_run.example()[2])
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=12 persistent=False\n"
                for r in range(8)
            )
        )
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            metrics(rank, audit, ref, run, False, 384)
            write(
                out / "reuse-checks.json", [example(rank, s) for s in range(201, 206)]
            )
            write(out / "update-checks.json", suite.merge_loop_checks(*optimizer(rank)))

    def test_prefix(self):
        proc = self.check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            json.loads(proc.stdout), dict(first=201, last=205, ranks=8, matched=40)
        )
        for path, a, b in (
            (self.attempt / "rank-6/reuse-checks.json", '"exact": 1', '"exact": 0'),
            (self.attempt / "rank-7/update-checks.json", '"reset": 1', '"reset": 0'),
            (self.root / "candidate.patch", "diff --git", "diff --bad"),
            (self.attempt / "tools/trace_rank.py", "reuse_probe", "ignored"),
        ):
            with self.subTest(path=path), replaced(path, a, b):
                self.assertNotEqual(self.check().returncode, 0)

    def test_plan(self):
        for changes in [
            dict(crop=768),
            dict(backend="native"),
            dict(shared_prefetch=8),
            dict(nodes=2),
            dict(stop=400),
            dict(first=True),
            dict(detached_reuse={}),
            dict(observe=1),
            dict(jobs=[["candidate", "clean-1", "off"]]),
        ]:
            with self.assertRaises(ValueError):
                prepare.validate(self.plan | changes)

    def test_report(self):
        rows = prepare.finish(self.root, self.attempt)
        result = report.report(9999, rows)
        report.validate(result, 9999)
        self.assertEqual(result["totals"]["live_gradients"], 640)
        for broken in (
            dict(rows=rows[:-1]),
            dict(rows=rows[::-1]),
            dict(job=10001),
            dict(helpers={}),
        ):
            with self.assertRaises(ValueError):
                report.validate(result | broken, 9999)

    def test_export_uses_generated_marker_bounds(self):
        run = self.run_dir.with_name("compare-cueq-384-9999")
        run.mkdir()
        self.addCleanup(run.rmdir)
        dispatch = run / "dispatch.json"
        dispatch.write_bytes((self.run_dir / "dispatch.json").read_bytes())
        self.addCleanup(dispatch.unlink)
        for name, data in {
            "prefix.json": json.dumps(dict(first=201, last=205, ranks=8, matched=40)),
            "partial-verified": "",
            "run": str(run),
        }.items():
            path = self.attempt / name
            path.write_text(data)
            self.addCleanup(path.unlink)
        with (
            replaced(self.attempt / "id", "100", "9999"),
            replaced(self.root / "submission/ids", "100", "9999"),
        ):
            self.assertEqual(report.extract(self.root, 9999)["matched"], 40)
            with (
                replaced(self.attempt / "config", "202 204", "203 203"),
                self.assertRaises(ValueError),
            ):
                report.extract(self.root, 9999)
