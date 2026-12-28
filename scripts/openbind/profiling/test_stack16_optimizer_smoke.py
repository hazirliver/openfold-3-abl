"""Local two-host optimizer prefix with synthetic receipts, no CUDA or cluster."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import rerun, stack16, suite, test_stack16
from scripts.openbind.profiling import stack16_optimizer_smoke as smoke
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_loop import optimizer
from scripts.openbind.profiling.test_stack_prefix import grad_rows


def receipts(rank):
    clip, avg, ema = optimizer(rank)
    return clip, [dict(row, samples=16) for row in avg], ema


def fixture(stage, job):
    """Build a fresh optimizer smoke given an existing test_stack16.stage_fixture."""

    def before_submit(path, value):
        if path.name == "plan.json":
            smoke.adapt(path.parent, value)
        write(path, value)

    with patch.object(test_stack16, "write", before_submit):
        root, folder, run = test_stack16.campaign_fixture(stage, job)
    dispatch = run / "dispatch.json"
    write(dispatch, read(dispatch) | {rerun.CLIP_CALL: 1})
    with patch.dict(os.environ, OF3_AUDIT_RANKS="16"):
        for rank in stack16.RANKS:
            path = folder / f"rank-{rank}/update-checks.json"
            checks = suite.merge_loop_checks(*receipts(rank))
            rows = [
                dict(r, optimizer=o) for r, o in zip(read(path), checks, strict=True)
            ]
            write(path, rows)
    return root


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = cls.stage = Path(tmp.name).resolve()
        cls.reference = test_stack16.stage_fixture(stage)
        root = cls.root = fixture(stage, 9701)
        cls.plan = read(root / "plan.json")
        cls.folder = folder = stack16.compare_runs.attempt(
            root, "candidate", "candidate-smoke"
        )
        cls.run_dir = stack16.compare_runs.run_path(folder)
        cls.env = dict(
            PAIR_ROOT=str(root),
            STAGE=str(stage),
            ATTEMPT=str(folder),
            MODE="markers",
            RUN_KEY="candidate-smoke",
            SLURM_PROCID="15",
            OUT=".",
            STOP="205",
            FIRST="202",
            LAST="204",
            DETAIL_RANK="0",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            ARM="turbo",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            OF3_PER_NODE="8",
            OF3_NODES="2",
            OF3_AUDIT_RANKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="16",
        )

    def test_dry_cli(self):
        from scripts.openbind.profiling.test_stack16_launch import ScaleLaunch

        cmd = [*ScaleLaunch.command, "--stack-16-optimizer", "--candidate-smoke"]
        rehearsal = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(rehearsal.returncode, 0, rehearsal.stderr)
        plan, _ = json.JSONDecoder().raw_decode(rehearsal.stdout)
        smoke.validate_plan(plan)
        self.assertEqual(plan["expected_calls"][-1], rerun.CLIP_CALL)
        self.assertIn("candidate candidate-smoke 100", rehearsal.stdout)
        self.assertIn("Local rehearsal only", rehearsal.stdout)

    def test_plan(self):
        base = smoke.normalized(self.plan)
        rerun.validate_stack16(base)
        with self.assertRaises(ValueError):
            rerun.validate_stack16(self.plan)
        for edits in (
            dict(stack16_optimizer_smoke=1),
            dict(stack16=1),
            dict(parent_job=8051),
            dict(audit_job=8431),
            dict(nodes=1),
            dict(stop=206),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(stack_loop=True),
            dict(patch_sha256=rerun.STACK_PLACEMENT_PATCH),
            dict(expected_calls=base["expected_calls"]),
            dict(changes=base["changes"]),
            dict(manifests=base["manifests"]),
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                smoke.validate_plan(self.plan | edits)
        with self.assertRaises(ValueError):
            smoke.adapt(self.root, base)

    def test_callback_merges_all_three_checks(self):
        rank = 15
        model, state = object(), SimpleNamespace()
        trainer = SimpleNamespace(global_rank=rank, world_size=16)
        hooks = {
            name: SimpleNamespace(install=Mock(return_value=rows))
            for name, rows in zip(
                ("verify_grad_foreach", "verify_grad_runs", "verify_ema"),
                receipts(rank),
                strict=True,
            )
        }
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.dict(sys.modules, torch=SimpleNamespace()),
            patch.multiple(profiling, **hooks, create=True),
            patch.object(profiling.verify_pair_grad, "install"),
        ):
            trace = runpy.run_path(
                str(self.root / "candidate/src" / smoke.TOOLS / "trace_rank.py")
            )
            trace["pair_smoke"](state, model, self.plan)
            with self.assertRaises(ValueError):
                trace["loop_smoke"](
                    state,
                    model,
                    SimpleNamespace(world_size=8, global_rank=rank),
                    self.plan,
                )
            trace["loop_smoke"](state, model, trainer, self.plan)
            for module in hooks.values():
                module.install.assert_called_once_with(model, trainer)
            state.update_checks.extend(
                dict(r, crop=768, rank=rank) for r in grad_rows()
            )
            self.assertEqual(
                trace["finish_loop"](state),
                read(self.folder / "rank-15/update-checks.json"),
            )

    def prefix(self):
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                "-m",
                "scripts.openbind.profiling.prefix",
                self.run_dir,
                self.stage / "audit-8432",
                self.reference,
            ],
            cwd=self.root / "candidate/src",
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_disposable_prefix(self):
        result = self.prefix()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), read(self.folder / "prefix.json"))
        for path, before, after in (
            (
                self.run_dir / "dispatch.json",
                f'"{rerun.CLIP_CALL}": 1',
                f'"{rerun.CLIP_CALL}": 2',
            ),
            (
                self.folder / "rank-15/update-checks.json",
                '"samples": 16',
                '"samples": 8',
            ),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.prefix()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ValueError", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_reader(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-", "9701"],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            input=Path(smoke.__file__).read_text(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(
            receipt["optimizer"], dict(updates=80, sums=240, ema_fields=391200)
        )
        self.assertEqual(receipt["backward_checks"], 12480)
        self.assertEqual(receipt["compiled_calls"], 2560)
        for field in ("private", "sha256", "seconds_per_update", str(self.root)):
            self.assertNotIn(field, result.stdout)

    def test_last_optimizer_receipt(self):
        path = self.folder / "rank-15/update-checks.json"
        rows = read(path)
        old = rows[-1]["optimizer"]
        try:
            for change in (
                None,
                dict(exact=True),
                dict(rank=7),
                dict(step=204),
                dict(extra=1),
                dict(samples=8),
                dict(reductions=2),
                dict(fields=4891),
                dict(bytes=0),
                dict(full=3905, sparse=242),
                dict(active=4146),
                dict(reset=0),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    rows[-1]["optimizer"] = None if change is None else old | change
                    write(path, rows)
                    smoke.optimizer_checks(self.folder)
            del rows[-1]["optimizer"]
            write(path, rows)
            with self.assertRaises(ValueError):
                smoke.extract(self.root, 9701)
        finally:
            rows[-1]["optimizer"] = old
            write(path, rows)

    def test_raw_dispatch_and_source(self):
        path = self.run_dir / "dispatch.json"
        calls = read(path)
        for value in (True, 0, -1, 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                smoke.projected(self.plan, calls | {rerun.CLIP_CALL: value})
        del calls[rerun.CLIP_CALL]
        with self.assertRaises(ValueError):
            smoke.projected(self.plan, calls)
        with (
            replaced(path, f'"{rerun.CLIP_CALL}": 1', f'"{rerun.CLIP_CALL}": 0'),
            self.assertRaises(ValueError),
        ):
            smoke.extract(self.root, 9701)
        with (
            replaced(
                self.root / "candidate/src" / smoke.TOOLS / "prefix.py",
                "stop == 205",
                "stop == 204",
            ),
            self.assertRaises(ValueError),
        ):
            smoke.stage(self.root, self.plan)
