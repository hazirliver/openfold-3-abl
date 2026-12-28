"""Replay the full numerical prefix checker in a staged, simulated 384 run."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import graph_depth, rerun, suite
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_norm384_probe import example
from scripts.openbind.profiling.test_stack_loop import optimizer
from scripts.openbind.profiling.test_stack_prefix import metrics


class GraphNormRun(unittest.TestCase):
    CLI = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--candidate-smoke",
        "--experiment",
        "graph-loop",
        "--candidate-backend",
        "cueq",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "12",
        "--shared-readinto",
        "--graph-norm-smoke",
        "--node",
        "worker-0",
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
            graph_norm_smoke=True,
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
        rerun.validate_norm384(plan)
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
        layout, checks, calls = example()
        write(run / "dispatch.json", calls)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=12 persistent=False\n"
                for r in range(8)
            )
        )
        for rank, receipt in enumerate(checks):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            if rank == 0:
                write(out / "pair-layout.json", layout)
            metrics(rank, audit, ref, run, False, 384)
            write(out / "update-checks.json", receipt)
            write(
                out / "optimizer-checks.json", suite.merge_loop_checks(*optimizer(rank))
            )

    def check(self):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                str(self.attempt / "tools/prefix.py"),
                self.run_dir,
                self.audit,
                self.ref,
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            env=dict(
                PYTHONPATH=str(self.root / "candidate/src"),
                PAIR_ROOT=str(self.root),
                STAGE=str(self.root),
                ATTEMPT=str(self.attempt),
                RUN_KEY="candidate-smoke",
                MODE="markers",
                STOP="205",
                ARM="cueq",
                PARENT="parent-cueq-384-8051",
                OF3_NODES="1",
                SLURM_JOB_NUM_NODES="1",
                OF3_PER_NODE="8",
                SLURM_NTASKS="8",
                OF3_AUDIT_RANKS="8",
                OF3_TRAIN_SEED="42",
                RUNTIME="8399",
            ),
        )

    def test_receipts(self):
        proc = self.check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            json.loads(proc.stdout), dict(first=201, last=205, ranks=8, matched=40)
        )
        for path, a, b in (
            (self.run_dir / "dispatch.json", "468", "467"),
            (self.attempt / "rank-7/optimizer-checks.json", '"reset": 1', '"reset": 0'),
            (
                self.attempt / "rank-5/update-checks.json",
                '"calls": 156',
                '"calls": 155',
            ),
            (self.root / "candidate.patch", "diff --git", "diff --bad"),
        ):
            with self.subTest(path=path), replaced(path, a, b):
                self.assertNotEqual(self.check().returncode, 0)

    def test_plan(self):
        for edit in (
            dict(first=202),
            dict(crop=768),
            dict(grad_sha256="f" * 64),
            dict(expected_calls=self.plan["expected_calls"][:2]),
            dict(jobs=[["candidate", "candidate-1", "off"]]),
            dict(observe=1),
        ):
            with self.assertRaises(ValueError):
                rerun.validate_norm384(self.plan | edit)

    def test_scope(self):
        for arg, value in (
            ("--shared-prefetch", "8"),
            ("--node", "worker-1,worker-2"),
            ("--candidate-smoke", "--candidate-markers"),
            ("--experiment", "group-index"),
        ):
            args = self.CLI.copy()
            args[args.index(arg) + (not arg.endswith("smoke"))] = value
            proc = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, proc.stderr)
