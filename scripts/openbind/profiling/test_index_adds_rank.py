"""CPU checks of first-batch dispatch, teardown and all 200 addition receipts."""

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

from scripts import openbind
from scripts.openbind.profiling import index_adds_rank as adapter
from scripts.openbind.profiling import queue_thread, rerun
from scripts.openbind.profiling import test_stack_adds_pair_rank as stock
from scripts.openbind.profiling.test_index16_pair_rank import load
from scripts.openbind.profiling.test_queue_thread import record

PIN = "60166ff538b85d4d5096f11dbca6b41de79af9d3587fdb330d34a55672c82e98"


class IndexedAdds(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / adapter.stock.ENTRY
        shutil.copyfile(rerun.HERE / self.path.name, self.path)
        self.assertEqual(adapter.adapt(self.root), PIN)
        self.worker = ModuleType("worker")
        self.worker.__package__ = "scripts.openbind.profiling"
        self.worker.__file__ = str(self.path)
        exec(compile(self.path.read_text(), self.path.name, "exec"), vars(self.worker))

    def test_staging_and_role(self):
        self.assertEqual(self.path.read_text(), adapter.source())
        with self.assertRaises(ValueError):
            adapter.adapt(self.root)
        with self.assertRaises(ValueError):
            adapter.adapt(rerun.HERE)
        for path in rerun.adds_files(rerun.HERE, control=True):
            shutil.copyfile(path, self.root / path.name)
        self.enterContext(patch.object(stock, "worker", self.worker))
        fixture = stock.RoleTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.test_binds_same_snapshot_to_distinct_attempts()
        for env, folder, path in fixture.paths.values():
            os.environ.update(env)
            for change in (
                dict(receiver_loop=True),
                dict(
                    expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]
                ),
            ):
                (folder.parents[1] / "plan.json").write_text(
                    json.dumps(fixture.plan | change)
                )
                with self.assertRaises(ValueError):
                    self.worker.role(path)

    def test_counts(self):
        calls = {rerun.INDEX_CALL: 8, adapter.BATCH_CALL: 4, rerun.PREP_CALL: 1}
        for check in (self.worker.counts, adapter.counts):
            before = calls.copy()
            self.assertEqual(
                check(calls), dict(first_index_calls=8, first_batch_checks=4)
            )
            self.assertEqual(calls, before)
            for key in (rerun.INDEX_CALL, adapter.BATCH_CALL, rerun.CLIP_CALL):
                for bad in (0, True, 1, None, 10, float(calls.get(key, 0))):
                    with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                        check(calls | {key: bad})
            for missing in (None, {}, {rerun.INDEX_CALL: 8}, {adapter.BATCH_CALL: 4}):
                with self.assertRaises(ValueError):
                    check(missing)

    def exercise(self, mode, rank=0, *, splits=8, checks=4, accepted=True, fault=None):
        # Only the Lightning initialization and model are fake. Keep the actual
        # dispatcher wrappers, receiver callbacks, teardown and file writes.
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            dispatch = load(rerun.HERE.parent / "dispatch.py")
        original = dispatch.DispatchCounts
        source = SimpleNamespace(
            _split_ordered_groups=int, _checked_index_batch=lambda: accepted
        )
        if fault == "missing":
            del source._checked_index_batch
        initial = vars(source).copy()

        class Manager:
            pass

        if fault == "optimizer":
            Manager._foreach_rescale = int
        modules = {
            rerun.CLIP_CALL.split(":")[0]: SimpleNamespace(
                PerSampleGradManager=Manager
            ),
            rerun.INDEX_CALL.split(":")[0]: source,
        }
        model = SimpleNamespace(grad_manager=Manager(), model=object())
        trainer = SimpleNamespace(
            global_step=200,
            world_size=8,
            global_rank=rank,
            local_rank=rank,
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
                        for _ in range(splits):
                            source._split_ordered_groups()
                        for _ in range(checks):
                            source._checked_index_batch()
                    else:
                        self.assertEqual(vars(source), initial)
                    callback.on_train_batch_end(trainer, model, None, None, i)
                    counter.on_train_batch_end(trainer, model, None, None, i)
                if fault == "receipt":
                    receipt.write_text("{}")
            except Exception as exc:
                counter.on_exception(trainer, model, exc)
                raise

        destination = folder / f"rank-{rank}"
        tracker = Mock()
        tracker.receipt.return_value = stock.proof(mode)
        receiver = Mock()
        expected = record(rank, 200)
        receiver.receipt.return_value = expected["deliveries"]
        with (
            patch.object(openbind, "dispatch", dispatch, create=True),
            patch.object(original, "on_train_start", start),
            patch.object(self.worker, "role", return_value=(folder, rank, mode)),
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
                    folder / "runner.yaml", SimpleNamespace(main=pilot), metrics
                )
            except Exception:
                self.assertFalse((destination / "adds-counts.json").exists())
                raise
            finally:
                tracker.remove.assert_called_once()
                self.assertIs(dispatch.DispatchCounts, original)
                self.assertIs(metrics.UpdateMetrics, Metrics)
                self.assertEqual(vars(source), initial)
        bind.assert_called_once_with(model.model, mode, crop=768)
        tracker.close.assert_called_once()
        self.assertEqual(
            json.loads((destination / "receiver.json").read_bytes()), expected
        )
        self.assertEqual(
            json.loads((destination / "adds-counts.json").read_bytes()),
            stock.example(rank, mode),
        )
        self.assertEqual(receipt.exists(), rank == 0)
        if rank == 0:
            self.assertEqual(
                json.loads(receipt.read_bytes()),
                {
                    rerun.INDEX_CALL: 8,
                    adapter.BATCH_CALL: 4,
                    rerun.PREP_CALL: 1,
                    rerun.CHUNK_CALL: 32,
                },
            )

    def test_both_arms(self):
        for mode in self.worker.MODES:
            for rank in (0, 7):
                self.exercise(mode, rank)
                for fault in ("missing", "optimizer"):
                    with self.assertRaisesRegex(ValueError, "optimizer route"):
                        self.exercise(mode, rank, fault=fault)
            for invalid in (dict(splits=6), dict(checks=5), dict(fault="receipt")):
                with self.assertRaisesRegex(ValueError, "indexed dispatch"):
                    self.exercise(mode, **invalid)
            for accepted in (False, 1):
                with self.assertRaisesRegex(ValueError, "fallback"):
                    self.exercise(mode, accepted=accepted)
