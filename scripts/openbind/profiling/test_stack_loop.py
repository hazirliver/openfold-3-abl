"""Local rehearsal of the one-node compiled stack plus optimizer smoke."""

import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import rerun, suite, verify_pair_grad
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_prefix import (
    chunk_rows,
    grad_rows,
    layout,
    metrics,
)


def optimizer(rank):
    base = [dict(rank=rank, step=i, exact=1) for i in range(201, 206)]
    sizes = dict(parameters=4147, elements=368293788)
    disabled = 243 if rank == 7 else 0
    clips = [
        dict(
            row,
            **sizes,
            reset=1,
            active=4147 - disabled,
            disabled=disabled,
            missing=0,
            clipped=0,
        )
        for row in base
    ]
    averages = [
        dict(row, **sizes, reductions=3, samples=8, zero=0, sparse=243, full=3904)
        for row in base
    ]
    ema = [dict(row, fields=4890, updated=4890, bytes=2286125420) for row in base]
    return clips, averages, ema


class StackLoopTest(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--stack-loop",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--crop",
        "768",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
    ]

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name)
        cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            experiment="stack-compile",
            shared_prefetch=8,
            stack_loop=True,
        )
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-smoke").read_text().strip()
        )
        run = cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        ref = cls.ref = root / "runs/compare-cueq-768-8058"
        audit = root / "audit-8050"
        for path in (run / "metrics", ref / "metrics", audit):
            path.mkdir(parents=True)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
                for r in range(8)
            )
        )
        cls.calls = {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "turbo_trimul_fallback": 16,
            "_cueq_triangle_attn": 16,
            rerun.NORM_CALL: 492,
            rerun.GRAD_CALL: 468,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
            rerun.CLIP_CALL: 1,
        }
        write(run / "dispatch.json", cls.calls)
        cls.env = dict(
            PAIR_ROOT=str(root),
            STAGE=str(root),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            STOP="205",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            PARENT="parent-cueq-384-8051",
            OF3_NODES="1",
            SLURM_JOB_NUM_NODES="1",
            OF3_PER_NODE="8",
            SLURM_NTASKS="8",
            OF3_AUDIT_RANKS="8",
            SLURM_PROCID="7",
            OUT=".",
        )
        with (
            patch.dict(os.environ, cls.env, clear=True),
            patch.dict(sys.modules, torch=SimpleNamespace()),
        ):
            cls.trace = runpy.run_path(str(attempt / "tools/trace_rank.py"))
            for rank in range(8):
                out = attempt / f"rank-{rank}"
                out.mkdir()
                (out / "prefix").write_text("205")
                if rank == 0:
                    write(out / "pair-layout.json", layout())
                metrics(rank, audit, ref, run, True)
                write(
                    run / f"chunk-{rank:05d}.json",
                    [dict(row, rank=rank) for row in chunk_rows(True)],
                )
                pairs = [dict(row, rank=rank, crop=768) for row in grad_rows()]
                merged = suite.merge_loop_checks(*optimizer(rank))
                write(
                    out / "update-checks.json",
                    [
                        dict(pair, optimizer=row)
                        for pair, row in zip(pairs, merged, strict=True)
                    ],
                )

    def check(self, **extra):
        output = io.StringIO()
        argv = ["prefix.py", self.run_dir, self.root / "audit-8050", self.ref]
        with (
            patch.dict(os.environ, self.env | extra, clear=True),
            patch.object(sys, "argv", argv),
            redirect_stdout(output),
        ):
            runpy.run_path(str(self.attempt / "tools/prefix.py"))
        self.assertEqual(
            json.loads(output.getvalue()),
            dict(first=201, last=205, ranks=8, matched=40),
        )

    def test_dry_job(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            text=True,
            capture_output=True,
            check=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.STACK_CONTROL_CORE)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.STACK_LOOP_CORE)
        self.assertEqual(
            set(plan["changes"]),
            {*rerun.STACK_LOOP_CHANGES, rerun.EXPERIMENTS["stack-compile"]},
        )
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
        self.assertIn("-t 00:15:00", cmd)
        self.assertEqual(
            (self.root / "submission/ids").read_text(),
            "candidate candidate-smoke 100\n",
        )
        self.assertEqual(
            (self.attempt / "config").read_text().strip(),
            "turbo 768 markers 202 204 205 0",
        )

    def test_scope(self):
        for extra in (
            [],
            ["--matched-screen"],
            ["--candidate-phases"],
            ["--candidate-markers"],
            ["--candidate-smoke", "--node", "a,b", "--per-node", "4"],
            ["--candidate-smoke", "--crop", "640"],
            ["--candidate-smoke", "--experiment", "pair-grad"],
            ["--candidate-smoke", "--expect-call", "extra"],
            ["--candidate-smoke", "--shared-readinto"],
            ["--candidate-smoke", "--candidate-backend", "cueq"],
            ["--candidate-smoke", "--pairs", "2"],
        ):
            with self.subTest(extra=extra):
                result = subprocess.run([*self.command, *extra], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
        for change in (
            dict(observe=1),
            dict(stack_loop=1),
            dict(nodes=2, per_node=4),
            dict(stop=400),
            dict(jobs=[]),
            dict(patch_sha256="0" * 64),
            dict(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL]),
            dict(changes={}),
            dict(shared_prefetch=12),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_stack_loop(self.plan | change)
        with self.assertRaises(ValueError):
            rerun.validate_phase_probe(self.plan)
        with self.assertRaises(ValueError):
            suite.check_chunks(self.plan, "candidate", self.calls, self.run_dir)
        with self.assertRaises(ValueError):
            suite.check_hybrid(self.plan, "turbo", self.calls)

    def test_callbacks(self):
        state, model = SimpleNamespace(), object()
        trainer = SimpleNamespace(global_rank=7, world_size=8)
        hooks = {
            name: SimpleNamespace(install=Mock(return_value=rows))
            for name, rows in zip(
                ("verify_grad_foreach", "verify_grad_runs", "verify_ema"),
                optimizer(7),
                strict=True,
            )
        }
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.multiple(profiling, **hooks, create=True),
            patch.object(verify_pair_grad, "install") as pair_probe,
        ):
            self.trace["pair_smoke"](state, model, self.plan)
            self.trace["loop_smoke"](state, model, trainer, self.plan)
            pair_probe.assert_called_once_with(7)
            for module in hooks.values():
                module.install.assert_called_once_with(model, trainer)
            state.update_checks.extend([dict(r, crop=768) for r in grad_rows()])
            merged = self.trace["finish_loop"](state)
            saved = self.attempt / "rank-7/update-checks.json"
            self.assertEqual(merged, json.loads(saved.read_text()))
            self.assertEqual(verify_pair_grad.validate(merged, 7), 780)
            state.loop_checks[2][-1]["exact"] = 0
            with self.assertRaises(ValueError):
                self.trace["finish_loop"](state)
            state.loop_checks[2][-1]["exact"] = 1
            state.update_checks.pop()
            with self.assertRaises(ValueError):
                self.trace["finish_loop"](state)

    def test_all_gates(self):
        self.check()
        receipts = self.attempt / "rank-7/update-checks.json"
        calls = self.run_dir / "dispatch.json"
        for path, old, new in (
            (calls, f'"{rerun.CLIP_CALL}": 1', f'"{rerun.CLIP_CALL}": 2'),
            (calls, "468", "467"),
            (calls, "32", "31"),
            (
                self.run_dir / "chunk-00007.json",
                '"rng_equal": true',
                '"rng_equal": false',
            ),
            (receipts, '"calls": 156', '"calls": 155'),
            (receipts, '"optimizer":', '"wrong":'),
            (receipts, '"reductions": 3', '"reductions": 2'),
            (receipts, '"samples": 8', '"samples": 7'),
            (receipts, '"exact": 1', '"exact": true'),
            (receipts, '"reset": 1', '"reset": 0'),
            (receipts, '"updated": 4890', '"updated": 4889'),
            (receipts, '"bytes": 2286125420', '"bytes": 0'),
            (receipts, '"sparse": 243, "full": 3904', '"sparse": 244, "full": 3903'),
            (self.root / "candidate.patch", "diff --git", "changed"),
            (
                self.root / "baseline/src" / rerun.EXPERIMENTS["grad-runs"],
                "class PerSampleGradManager",
                "class Untrusted",
            ),
        ):
            with (
                self.subTest(old=old),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                self.check()
        for change in (
            dict(SLURM_NTASKS="16"),
            dict(OF3_OBSERVE="other"),
            dict(STOP="244"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(**change)
