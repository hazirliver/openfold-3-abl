"""Check both indexed optimizer worker roles without model or cluster access."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import index_optimizer_rank as adapter
from scripts.openbind.profiling import queue_thread, rerun
from scripts.openbind.profiling import stack_adds_pair_rank as fusion
from scripts.openbind.profiling import test_stack_optimizer_pair_rank as original
from scripts.openbind.profiling.test_index16_pair_rank import load
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack_adds_pair_rank import example, proof

PIN = "9818a6aeefc700dadb9c74b4a4cdcd7b390349f1687102f8dd40670fb0536bbe"


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / adapter.stock.ENTRY
        shutil.copyfile(rerun.HERE / self.path.name, self.path)
        self.assertEqual(adapter.adapt(self.root), PIN)
        self.worker = ModuleType("worker")
        self.worker.__file__ = str(self.path)
        exec(compile(self.path.read_bytes(), self.path.name, "exec"), vars(self.worker))

    def test_roles(self):
        with self.assertRaises(ValueError):
            adapter.adapt(self.root)
        with self.assertRaises(ValueError):
            adapter.adapt(rerun.HERE)
        plan = dict(
            stack_optimizer_rank_sha256=PIN,
            adds_fast_sha256=adapter.fusion.FAST,
            receiver_sha256=rerun.RECEIVER_SHA256,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
            index_smoke_job=9721,
            combined_smoke_job=9968,
            optimizer_smoke_job=10000,
        )
        for key in adapter.stock.KEYS:
            env, attempt, path, entry = original.OptimizerWorkerTests.environment(
                self, key, 7
            )
            for folder in (entry.parent, attempt, path.parent, attempt.parent / "plan"):
                folder.mkdir(parents=True)
            (attempt / "run").write_text(str(path.parent))
            pointer = attempt.parent / "plan" / key
            pointer.write_text(str(attempt))
            fast = self.worker.adds_fast
            files = [
                self.path,
                Path(fast.__file__),
                *rerun.adds_files(rerun.HERE, True),
            ]
            for file in files:
                shutil.copyfile(file, entry.parent / file.name)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(self.worker, "__file__", str(entry)),
                patch.object(fast, "__file__", str(entry.parent / "adds_fast.py")),
                patch.object(self.worker.pair, "validate_plan") as check,
            ):
                file = self.root / "plan.json"
                file.write_text(json.dumps(plan))
                self.assertEqual(
                    self.worker.role(path), (attempt, 7, key == "candidate-batched")
                )
                check.assert_called_once_with(plan)
                for change in (
                    dict(index_smoke_job=9721.0),
                    dict(combined_smoke_job=9721),
                    dict(optimizer_smoke_job=9968),
                    dict(receiver_loop=True),
                    dict(adds_fast_sha256="0" * 64),
                    dict(stack_optimizer_rank_sha256="0" * 64),
                    dict(expected_calls=plan["expected_calls"] + [rerun.CLIP_CALL]),
                ):
                    file.write_text(json.dumps(plan | change))
                    with self.assertRaises(ValueError):
                        self.worker.role(path)
                file.write_text(json.dumps(plan))
                pointer.write_text("wrong")
                with self.assertRaises(ValueError):
                    self.worker.role(path)

    def test_first_draw(self):
        for check in (self.worker.counts, adapter.counts):
            for batched in (False, True):
                calls = {rerun.INDEX_CALL: 8, adapter.BATCH_CALL: 4}
                if batched:
                    calls[rerun.CLIP_CALL] = 1
                before = calls.copy()
                self.assertEqual(
                    check(calls, batched),
                    dict(first_index_calls=8, first_batch_checks=4),
                )
                self.assertEqual(calls, before)
                for bad in (not batched, int(batched), None):
                    with self.assertRaises(ValueError):
                        check(calls, bad)
                for name in (rerun.INDEX_CALL, adapter.BATCH_CALL, rerun.CLIP_CALL):
                    for value in (None, True, 0, 2, float(calls.get(name, 1))):
                        with self.assertRaises(ValueError):
                            check(calls | {name: value}, batched)

    def test_fusion_coverage(self):
        for rank in range(8):
            rows = example(rank, "fused")
            self.assertEqual(
                self.worker.validate(rows, rank), fusion.validate(rows, rank, "fused")
            )
            for bad in (rows[:-1], rows[::-1], example(rank, "original")):
                with self.assertRaises(ValueError):
                    self.worker.validate(bad, rank)

    def exercise(self, batched, rank, fault=None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            dispatch = load(rerun.HERE.parent / "dispatch.py")
        counter_type = dispatch.DispatchCounts
        source = SimpleNamespace(
            _split_ordered_groups=int, _checked_index_batch=lambda: fault != "fallback"
        )
        if fault == "missing":
            del source._checked_index_batch
        initial = vars(source).copy()

        class Manager:
            pass

        def rescale(manager):
            self.assertIsInstance(manager, Manager)

        if batched != (fault == "optimizer"):
            Manager._foreach_rescale = rescale
        modules = {
            rerun.CLIP_CALL.split(":")[0]: SimpleNamespace(
                PerSampleGradManager=Manager
            ),
            rerun.INDEX_CALL.split(":")[0]: source,
        }
        model = SimpleNamespace(grad_manager=Manager(), model=object())
        trainer = SimpleNamespace(
            global_rank=rank,
            local_rank=rank,
            world_size=8,
            global_step=200,
            is_global_zero=rank == 0,
        )

        class Metrics:
            observer = object()
            warmup = 20

            def on_fit_start(self, *args):
                pass

            def on_train_start(self, *args):
                pass

            def on_train_batch_end(self, trainer, *args):
                self.step = trainer.global_step

        def start(counter, trainer, pl_module):
            counter.compiled = counter.chunk_smoke = False
            counter.chunk_observer = object()
            if trainer.is_global_zero:
                counter.stack = ExitStack()
                counter.expected = [rerun.PREP_CALL, rerun.CHUNK_CALL]
                counter.counts.update({rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32})

        metrics = SimpleNamespace(UpdateMetrics=Metrics)
        receipt = folder / "dispatch.json"

        def pilot(path):
            callback = metrics.UpdateMetrics()
            callback.on_fit_start(trainer, model)
            callback.on_train_start(trainer, model)
            counter = dispatch.DispatchCounts(folder)
            try:
                counter.on_train_start(trainer, model)
                for i in range(200):
                    trainer.global_step += 1
                    if i == 0:
                        for _ in range(7 if fault == "splits" else 8):
                            source._split_ordered_groups()
                        for _ in range(3 if fault == "checks" else 4):
                            source._checked_index_batch()
                        if batched and fault != "clip":
                            model.grad_manager._foreach_rescale()
                    else:
                        self.assertEqual(vars(source), initial)
                    callback.on_train_batch_end(trainer, model, None, None, i)
                    counter.on_train_batch_end(trainer, model, None, None, i)
                if fault == "file":
                    receipt.write_text("{}")
            except Exception as exc:
                counter.on_exception(trainer, model, exc)
                raise

        directory = folder / f"rank-{rank}"
        tracker, receiver = Mock(), Mock()
        tracker.receipt.return_value = proof("original" if fault == "mode" else "fused")
        expected = record(rank, 200)
        receiver.receipt.return_value = expected["deliveries"]
        with (
            patch.object(counter_type, "on_train_start", start),
            patch.object(self.worker, "role", return_value=(folder, rank, batched)),
            patch.object(self.worker, "import_module", side_effect=modules.__getitem__),
            patch.object(
                self.worker.adds_fast, "install", return_value=tracker
            ) as bind,
            patch.object(
                queue_thread, "training_prefix", return_value=nullcontext(receiver)
            ),
            patch.object(queue_thread, "usage", side_effect=expected["resources"]),
            patch("builtins.print"),
        ):
            try:
                self.worker.run(
                    folder / "runner.yaml",
                    SimpleNamespace(main=pilot),
                    metrics,
                    dispatch,
                )
            except Exception:
                self.assertFalse((directory / "adds-counts.json").exists())
                raise
            finally:
                tracker.remove.assert_called_once()
                self.assertIs(dispatch.DispatchCounts, counter_type)
                self.assertIs(metrics.UpdateMetrics, Metrics)
                self.assertEqual(vars(source), initial)
                if batched != (fault == "optimizer"):
                    self.assertIs(Manager._foreach_rescale, rescale)
        bind.assert_called_once_with(model.model, "fused", crop=768)
        tracker.close.assert_called_once()
        self.assertEqual(
            json.loads((directory / "receiver.json").read_bytes()), expected
        )
        self.assertEqual(
            json.loads((directory / "adds-counts.json").read_bytes()),
            example(rank, "fused"),
        )
        self.assertEqual(receipt.exists(), rank == 0)
        if rank == 0:
            self.worker.counts(json.loads(receipt.read_bytes()), batched)

    def test_callbacks(self):
        for batched in (False, True):
            for rank in (0, 7):
                self.exercise(batched, rank)
                for fault in ("missing", "optimizer", "mode"):
                    with self.subTest(fault=fault), self.assertRaises(ValueError):
                        self.exercise(batched, rank, fault)
            for fault in ("splits", "checks", "fallback", "file"):
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    self.exercise(batched, 0, fault)
        with self.assertRaises(ValueError):
            self.exercise(True, 0, "clip")


if __name__ == "__main__":
    unittest.main()
