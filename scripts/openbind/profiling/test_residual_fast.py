"""Offline timing receipts and checkpointed CPU residual rehearsals."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts import openbind
from scripts.openbind.profiling import queue_thread, rerun
from scripts.openbind.profiling import residual_fast as fast
from scripts.openbind.profiling import residual_trial as trial
from scripts.openbind.profiling import test_residual_trial as fixture
from scripts.openbind.profiling.test_queue_thread import record


def example(recycles=1):
    return dict(
        version=1,
        crop=768,
        blocks=52,
        recycles=recycles,
        no_grad=208 * recycles,
        forward=208,
        recompute=208,
        backward=208,
        dense=156 * (recycles + 2),
        transposed=52 * (recycles + 2),
        grad_dense=156,
        grad_transposed=52,
        fused_calls=208 * (recycles + 2),
    )


def rows(rank):
    return [dict(rank=rank, step=i, proof=example()) for i in range(201, 401)]


class Proofs(unittest.TestCase):
    def test_schema(self):
        for r in range(4):
            row = example(r)
            self.assertIs(fast.validate(row), row)
        for key, value in example().items():
            for bad in (True, float(value), value - 1):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    fast.validate(example() | {key: bad})
        for row in (
            fixture.example(),
            example(4),
            example(-1),
            example() | {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                fast.validate(row)
        with self.assertRaises(ValueError):
            fast.validate(example() | {"crop": 8}, crop=8)
        with self.assertRaises(ValueError):
            trial.validate(example())

    def test_coverage(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rank in range(8):
            directory = folder / f"rank-{rank}"
            directory.mkdir()
            (directory / "resource-check.json").write_text(
                json.dumps(record(rank, 200)["resources"])
            )
        stock = fast.coverage(folder, False)
        self.assertEqual(stock["snapshots"], 24)
        self.assertEqual(stock["rank_updates"], 0)
        self.assertFalse(any(stock[k] for k in fast.FIELDS))
        with self.assertRaises(ValueError):
            fast.coverage(folder, True)
        for rank in range(8):
            path = folder / f"rank-{rank}/residual-coverage.json"
            path.write_text(json.dumps(rows(rank)))
        self.assertEqual(
            fast.coverage(folder, True),
            dict(
                ranks=8,
                updates=200,
                snapshots=24,
                rank_updates=1600,
                **{k: 1600 * example()[k] for k in fast.FIELDS},
            ),
        )
        with self.assertRaises(ValueError):
            fast.coverage(folder, False)
        for record_change in (
            {"rank": 6},
            {"step": 399},
            {"proof": example(2)},
            {"proof": fixture.example()},
            {"proof": example() | {"backward": 207}},
        ):
            changed = rows(7)
            changed[-1].update(record_change)
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                fast.coverage(folder, True)
        path.unlink()
        path.symlink_to(folder / "rank-0/residual-coverage.json")
        with self.assertRaises(ValueError):
            fast.coverage(folder, True)


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class Timing(unittest.TestCase):
    setUp = fixture.Rehearsal.setUp
    step = fixture.Rehearsal.step
    restored = fixture.Rehearsal.restored

    def attach(self):
        import torch

        scope = trial._install(self.model, 8, torch.device("cpu"))
        with patch.object(trial, "install", return_value=scope) as setup:
            tracker = fast.install(self.model)
            setup.assert_called_once_with(self.model, crop=768)
        self.addCleanup(tracker.remove)
        return tracker

    def test_native_parity_without_shadow(self):
        import torch

        from scripts.openbind.profiling.residual_bf16 import _Residual

        native_draw = torch.nn.Dropout.forward
        fused_forward = _Residual.forward
        seen, launches = [], []

        def draw(child, x):
            mask = native_draw(child, x)
            seen.append(mask.detach().clone())
            return mask

        def count(ctx, x, update, mask):
            launches.append(x.stride())
            return fused_forward(ctx, x, update, mask)

        with patch.object(torch.nn.Dropout, "forward", draw):
            before = torch.get_rng_state()
            native = self.step(recycles=3)
            original = seen.copy()
            seen.clear()
            torch.set_rng_state(before)
            tracker = self.attach()
            with (
                patch.object(_Residual, "forward", staticmethod(count)),
                patch.object(trial._Tracker, "_draw", side_effect=AssertionError),
                patch.object(trial._Tracker, "_watch_grad", side_effect=AssertionError),
                patch.object(trial, "_same", side_effect=AssertionError),
                patch.object(trial, "_finite", side_effect=AssertionError),
                patch.object(trial, "_rng", side_effect=AssertionError),
                patch.object(torch.cuda, "synchronize", side_effect=AssertionError),
            ):
                result = self.step(recycles=3)
                self.assertFalse(tracker.scope.saved)
                self.assertEqual(tracker.close(), example(3) | {"crop": 8})
        self.assertEqual(len(launches), 1040)
        self.assertEqual(launches.count((8192, 128, 1024, 1)), 260)
        self.assertEqual(len(original), len(launches))
        for a, b in zip(original, seen, strict=True):
            trial._same(a, b, "mask")
        trial._same(native[0], result[0], "output")
        trial._same(native[1], result[1], "input gradient")
        self.assertTrue(torch.equal(native[2], result[2]))
        self.restored()

    def test_coverage_and_abort(self):
        with self.assertRaises(ValueError):
            fast.install(self.model, crop=8)
        tracker = self.attach()
        self.step(0)
        self.assertEqual(tracker.close(), example(0) | {"crop": 8})
        with self.assertRaises(ValueError):
            tracker.close()
        for error in ("missing", "replay", "gradient", "shadow"):
            tracker = self.attach()
            self.step(0, count=51 if error == "missing" else 52)
            if error == "replay":
                tracker.scope.visits[0]["recompute"] = 0
            if error == "gradient":
                tracker.scope.counts["grad_dense"] -= 1
            if error == "shadow":
                tracker.scope.counts["rng_checks"] = 1
            with self.subTest(error=error), self.assertRaises(ValueError):
                tracker.close()
            self.restored()
        with (
            patch.object(fast, "_Timing", side_effect=ValueError),
            self.assertRaises(ValueError),
        ):
            self.attach()
        self.restored()

    def test_guards_and_no_hook_bypass(self):
        pair = self.pairs[0]
        tracker = self.attach()
        for z in (self.z.float(), self.z.transpose(1, 2)):
            with self.assertRaises(ValueError):
                pair(z, self.mask)
        row = pair.ps_dropout_row_layer
        for layer in (row, row.dropout):
            with (
                layer.register_forward_hook(lambda *_: None),
                self.assertRaises(ValueError),
            ):
                pair(self.z, self.mask)
        with patch.object(row.dropout, "p", 0.1), self.assertRaises(ValueError):
            pair(self.z, self.mask)
        with patch.object(row, "batch_dim", [-2]), self.assertRaises(ValueError):
            pair(self.z, self.mask)
        tracker.remove()
        self.restored()


class Metrics:
    def on_train_start(self, trainer, pl_module):
        self.warmup = 20
        self.observer = object()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.microbatches = [dict(batch_idx=batch_idx, tokens=768, recycles=1)]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.microbatches.clear()

    def on_exception(self, trainer, pl_module, exception):
        self.error = exception


class Rank(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.attempt = self.root / "candidate/trial"
        self.attempt.mkdir(parents=True)
        self.out = self.attempt / "rank-3"
        self.trainer = SimpleNamespace(
            global_step=200, global_rank=3, local_rank=3, world_size=8
        )
        self.module = SimpleNamespace(model=object())
        self.metrics = SimpleNamespace(UpdateMetrics=Metrics)
        self.pilot = SimpleNamespace(main=self.fit)
        self.setup = self.enterContext(patch.object(fast, "install"))
        self.tracker = self.setup.return_value
        self.tracker.close.side_effect = example
        self.snapshots = record(3, 200)["resources"]
        self.usage = self.enterContext(
            patch.object(queue_thread, "usage", side_effect=self.snapshots)
        )
        self.count = 200
        self.abort = None

    def fit(self, path):
        callback = self.metrics.UpdateMetrics()
        callback.on_train_start(self.trainer, self.module)
        for i in range(self.count):
            callback.on_train_batch_start(self.trainer, self.module, None, i)
            if i == 1 and self.abort:
                error = RuntimeError("interrupted")
                if self.abort == "callback":
                    callback.on_exception(self.trainer, self.module, error)
                raise error
            self.trainer.global_step += 1
            callback.on_train_batch_end(self.trainer, self.module, None, None, i)
            self.assertEqual(callback.microbatches, [])
            self.assertFalse(any(self.out.iterdir()))

    def execute(self, key="candidate-fused"):
        with patch.object(queue_thread, "training_prefix", side_effect=AssertionError):
            fast.run(Path("runner.yaml"), 3, key, self.out, self.metrics, self.pilot)

    def resources(self):
        self.assertEqual(self.usage.call_args_list, [call(i) for i in (201, 220, 400)])
        self.assertEqual(
            json.loads((self.out / "resource-check.json").read_bytes()), self.snapshots
        )
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_plain(self):
        self.execute("candidate-plain")
        self.resources()
        self.setup.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [self.out / "resource-check.json"])

    def test_fused(self):
        self.execute()
        self.resources()
        self.assertEqual(
            self.setup.call_args_list, [call(self.module.model, crop=768)] * 200
        )
        self.assertEqual(self.tracker.close.call_count, 200)
        self.assertEqual(
            json.loads((self.out / "residual-coverage.json").read_bytes()), rows(3)
        )

    def test_callback_abort(self):
        self.abort = "callback"
        with self.assertRaises(RuntimeError):
            self.execute()
        self.tracker.remove.assert_called_once_with()
        self.assertFalse(any(self.out.iterdir()))
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_pilot_abort(self):
        self.abort = "pilot"
        with self.assertRaises(RuntimeError):
            self.execute()
        self.tracker.remove.assert_called_once_with()
        self.assertFalse(any(self.out.iterdir()))

    def test_recycle_mismatch(self):
        self.tracker.close.side_effect = lambda: example(2)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_wrong_rank_role_and_short_run(self):
        with self.assertRaises(ValueError):
            self.execute("candidate-pack")
        self.assertFalse(self.out.exists())
        self.trainer.local_rank = 2
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))
        self.out.rmdir()
        self.trainer.local_rank = 3
        self.count = 199
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_entry_point(self):
        env = dict(
            PAIR_ROOT=str(self.root),
            ATTEMPT=str(self.attempt),
            SLURM_PROCID="3",
            RUN_KEY="candidate-plain",
            MODE="off",
            STOP="400",
            OF3_OBSERVE=str(self.root / "observations/candidate-plain"),
        )
        (self.root / "plan.json").write_text("{}")
        entry = Path(fast.__file__)
        validate = Mock()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", [str(entry), "runner.yaml"]),
            patch.object(openbind, "metrics", self.metrics, create=True),
            patch.object(openbind, "pilot_rank", self.pilot, create=True),
            patch.multiple(
                rerun,
                create=True,
                validate_residual_pair=validate,
                RESIDUAL_FAST=rerun.sha(entry),
            ),
        ):
            for changes in (
                dict(MODE="markers"),
                dict(STOP="205"),
                dict(OF3_OBSERVE="bad"),
            ):
                with patch.dict(os.environ, changes), self.assertRaises(ValueError):
                    runpy.run_path(str(entry), run_name="__main__")
            with (
                patch.object(rerun, "RESIDUAL_FAST", "0" * 64),
                self.assertRaises(ValueError),
            ):
                runpy.run_path(str(entry), run_name="__main__")
            validate.reset_mock()
            runpy.run_path(str(entry), run_name="__main__")
            validate.assert_called_once_with({})
        self.resources()


if __name__ == "__main__":
    unittest.main()
