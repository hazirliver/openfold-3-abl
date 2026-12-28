"""Rehearse an indexed, fused prefix using the archived 9721 and 9513 receipts."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import wraps
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.openbind.profiling import index_adds_smoke as run
from scripts.openbind.profiling import index_adds_smoke_probe as probe
from scripts.openbind.profiling import test_stack_index as base
from scripts.openbind.profiling import test_verify_adds_control as control
from scripts.openbind.profiling.test_adds_fast import example
from scripts.openbind.profiling.test_graph_depth import replaced, write


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = run.stage(tmp / "pilot")
        spec = importlib.util.spec_from_file_location(
            "scripts.openbind.profiling._staged", cls.folder / "rerun.py"
        )
        staged = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(staged)
        archive = run.rerun.ROOT / "docs/research/profiling/hopper-20261225"
        decisions = probe.read(archive / "group-index-batch-768-live.json")
        proofs = probe.read(archive / "bias-adds-768-control.json")["proofs"]

        class Fixture(base.StackIndexTest):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        with (
            patch.object(base, "rerun", staged),
            patch.object(base, "rows", decisions["per_rank"].__getitem__),
        ):
            Fixture.setUpClass()
        cls.case = case = Fixture
        cls.staged = staged
        case.calls[staged.INDEX_CALL] = decisions["first_calls"]
        write(case.run_dir / "dispatch.json", case.calls)
        for rank in range(8):
            folder = case.attempt / f"rank-{rank}"
            name = f"rank-{rank:05d}.jsonl"
            for metrics in (
                case.ref / "metrics" / name,
                case.run_dir / "metrics" / (name + ".partial"),
            ):
                rows = [json.loads(line) for line in metrics.read_text().splitlines()]
                for i, recycles in enumerate((1, 3, 1, 2, 1), 1):
                    rows[i]["microbatches"][0]["recycles"] = recycles
                metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            write(
                folder / "adds-checks.json",
                [
                    dict(step=p["step"], rank=rank, proof=p)
                    for p in proofs[rank * 5 : rank * 5 + 5]
                ],
            )
            write(
                folder / "fused-counts.json",
                [
                    dict(step=step, rank=rank, proof=example("fused"))
                    for step in range(201, 206)
                ],
            )
        result = cls.prefix()
        if result.returncode:
            raise ValueError(result.stderr)
        (case.attempt / "prefix.json").write_text(result.stdout)
        (case.attempt / "partial-verified").touch()
        (case.attempt / "run").write_text(str(case.run_dir))

    @classmethod
    def prefix(cls):
        case = cls.case
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                case.attempt / "tools/prefix.py",
                case.run_dir,
                case.root / "audit-8050",
                case.ref,
            ],
            cwd=case.root,
            env=case.env,
            capture_output=True,
            text=True,
        )

    def reader(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", "100"],
            cwd=self.case.root,
            env=self.case.env,
            text=True,
            capture_output=True,
            input=run.emit(),
        )

    def test_dry_scope(self):
        run.prior()
        dry = io.StringIO()
        with redirect_stdout(dry):
            run.launch(self.folder, "worker-5")
        self.assertIn("candidate candidate-smoke 100", dry.getvalue())
        self.assertIn("Local rehearsal only", dry.getvalue())
        self.assertIn("00:15:00", (self.case.root / "submission/commands").read_text())
        self.assertEqual(self.case.plan["manifests"]["candidate/core"], run.live.CORE)
        self.assertNotIn("receiver_loop", self.case.plan)
        for field in [*run.FIELDS, "index_patch_sha256", "train_seed", "stop"]:
            for check in (self.staged.validate_stack_index, self.staged.validate_adds):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check(self.case.plan | {field: None})
        with self.assertRaises(ValueError):
            run.command(self.folder, "worker-1,worker-2")

    def test_reader(self):
        result = self.reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["job"], 100)
        self.assertEqual(data["index"]["batch_calls"], 309)
        self.assertEqual(data["native_gradient_checks"], 6240)
        self.assertEqual(data["additions"]["fused"], 1920)
        self.assertEqual(data["additions"]["exact_tensors"], 1680)
        with self.assertRaises(ValueError):
            run.validate(data, 100)
        data["job"] = 9999
        run.validate(data, 9999)
        for field in ("fused", "rng_checks", "bf16_hooks", "exact_tensors"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                run.validate(data | {"additions": data["additions"] | {field: 0}}, 9999)

    def test_reject_incomplete_evidence(self):
        folder = self.case.attempt / "rank-7"
        for name, before, after in (
            ("fused-counts.json", '"fused": 48', '"fused": 47'),
            ("adds-checks.json", '"eligible": 1', '"eligible": 0'),
            ("adds-checks.json", '"dtype": 2', '"dtype": 1'),
            ("index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            ("update-checks.json", '"step": 201', '"step": 200'),
        ):
            with self.subTest(name=name), replaced(folder / name, before, after):
                self.assertNotEqual(self.prefix().returncode, 0)
                self.assertNotEqual(self.reader().returncode, 0)

    def test_marker_binding_and_abort(self):
        fast = Mock()
        fast.original = lambda: None
        fast.timed = wraps(fast.original)(lambda: None)
        fast.module._attention = fast.timed
        with (
            patch.object(probe, "sources"),
            patch.object(probe.adds_fast, "install", return_value=fast) as install,
        ):
            fusion = probe.Fusion(None, self.case.plan)
        install.assert_called_once_with(None, "fused", crop=768)
        with self.assertRaises(ValueError):
            fusion.bind()
        fast.module._attention = wraps(fast.timed)(lambda: None)
        fusion.bind()
        fusion.advance(201, 0, self.folder)
        with self.assertRaises(ValueError):
            fusion.advance(203, 0, self.folder)
        fusion.remove()
        fast.receipt.assert_not_called()
        fast.remove.assert_called_once()
        self.assertIs(fast.module._attention, fast.timed)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class LiveBackward(unittest.TestCase):
    setUp = control.ControlTests.setUp
    attention = control.ControlTests.attention
    backward = control.ControlTests.backward

    def test_fused_live_with_marker_and_first_dispatch(self):
        # Reproduce first-batch wrapper ordering with CPU checkpointed inputs.
        fast = probe.adds_fast._Timing(self.module, self.torch.device("cpu"), "fused")
        with (
            patch.object(probe, "sources"),
            patch.object(probe.adds_fast, "install", return_value=fast),
        ):
            fusion = probe.Fusion(None, {})
        self.addCleanup(fusion.remove)

        @wraps(fast.timed)
        def marker(*args, **kwargs):
            return fast.timed(*args, **kwargs)

        @wraps(marker)
        def dispatch(*args, **kwargs):
            return marker(*args, **kwargs)

        self.module._attention = marker
        fusion.bind()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        before = self.torch.get_rng_state()
        for step in range(201, 206):
            if step == 201:
                self.module._attention = dispatch
            fusion.advance(step, 0, folder)
            capture = control.control.trial._Tracker(
                self.module, self.torch.device("cpu"), 0, step
            )
            tracker = control.control._Control(capture)
            self.addCleanup(tracker.remove)
            self.assertIs(tracker.stock, self.original)
            self.backward(True)
            self.assertEqual(tracker.close()["eligible"], 1)
            if step == 201:
                self.module._attention = marker
        fusion.advance(206, 0, folder)
        self.assertIs(self.module._attention, self.original)
        self.assertEqual(len(probe.read(folder / "fused-counts.json")), 5)
        self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
