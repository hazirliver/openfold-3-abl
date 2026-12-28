"""Exercise both synchronous BMM timing arms with synthetic callbacks only."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts import openbind
from scripts.openbind.profiling import bmm_pack_fast, bmm_rank, queue_thread, rerun
from scripts.openbind.profiling.test_bmm_pack_fast import example
from scripts.openbind.profiling.test_queue_thread import record


def rows(rank):
    return [dict(rank=rank, step=i, proof=example()) for i in range(201, 401)]


class Metrics:
    def on_train_start(self, trainer, pl_module):
        self.warmup = 20
        self.observer = object()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.started = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.step = trainer.global_step

    def on_exception(self, trainer, pl_module, exception):
        self.error = exception


class TimingCallbacks(unittest.TestCase):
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
        self.install = self.enterContext(patch.object(bmm_pack_fast, "install"))
        self.tracker = self.install.return_value
        self.tracker.close.side_effect = example
        self.snapshots = record(3, 200)["resources"]
        self.usage = self.enterContext(
            patch.object(queue_thread, "usage", side_effect=self.snapshots)
        )
        self.count = 200
        self.abort = None

    def fit(self, path):
        self.assertEqual(path, Path("runner.yaml"))
        callback = self.callback = self.metrics.UpdateMetrics()
        callback.on_train_start(self.trainer, self.module)
        for i in range(self.count):
            callback.on_train_batch_start(self.trainer, self.module, None, i)
            self.assertEqual(callback.started, 200 + i)
            if i == 2 and self.abort:
                error = RuntimeError("interrupted")
                if self.abort == "callback":
                    callback.on_exception(self.trainer, self.module, error)
                raise error
            self.trainer.global_step += 1
            callback.on_train_batch_end(self.trainer, self.module, None, None, i)
            self.assertEqual(callback.step, 201 + i)
            self.assertFalse(any(self.out.iterdir()))

    def execute(self, key="candidate-pack"):
        bmm_rank.run(Path("runner.yaml"), 3, key, self.out, self.metrics, self.pilot)

    def check_resources(self):
        self.assertEqual(self.usage.call_args_list, [call(i) for i in (201, 220, 400)])
        self.assertEqual(
            json.loads((self.out / "resource-check.json").read_bytes()), self.snapshots
        )
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_stock(self):
        with patch.object(queue_thread, "training_prefix") as receiver:
            self.execute("candidate-stock")
            receiver.assert_not_called()
        self.check_resources()
        self.install.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [self.out / "resource-check.json"])

    def test_pack(self):
        with patch.object(queue_thread, "training_prefix") as receiver:
            self.execute()
            receiver.assert_not_called()
        self.check_resources()
        self.assertEqual(
            self.install.call_args_list, [call(self.module.model, crop=768)] * 200
        )
        self.assertEqual(self.tracker.close.call_count, 200)
        self.tracker.remove.assert_not_called()
        self.assertEqual(
            json.loads((self.out / "bmm-coverage.json").read_bytes()), rows(3)
        )

    def test_abort_callback(self):
        self.abort = "callback"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.execute()
        self.assertIsInstance(self.callback.error, RuntimeError)
        self.assertEqual(self.tracker.close.call_count, 2)
        self.tracker.remove.assert_called_once_with()
        self.assertIs(self.metrics.UpdateMetrics, Metrics)
        self.assertFalse(any(self.out.iterdir()))

    def test_abort_without_callback(self):
        self.abort = "pilot"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.execute()
        self.tracker.remove.assert_called_once_with()
        self.assertIs(self.metrics.UpdateMetrics, Metrics)
        self.assertFalse(any(self.out.iterdir()))

    def test_incomplete_proof(self):
        self.tracker.close.side_effect = lambda: dict(example(), packed_products=31)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_short_run(self):
        self.count = 199
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_wrong_role_or_rank(self):
        with self.assertRaises(ValueError):
            self.execute("candidate-receive")
        self.assertFalse(self.out.exists())
        self.trainer.local_rank = 2
        with self.assertRaises(ValueError):
            self.execute()
        self.install.assert_not_called()

    def test_entry(self):
        env = dict(
            PAIR_ROOT=str(self.root),
            ATTEMPT=str(self.attempt),
            SLURM_PROCID="3",
            RUN_KEY="candidate-pack",
            MODE="off",
            STOP="400",
            OF3_OBSERVE=str(self.root / "observations/candidate-pack"),
        )
        (self.root / "plan.json").write_text("{}")
        entry = Path(bmm_rank.__file__)
        validate = Mock()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", [str(entry), "runner.yaml"]),
            patch.object(openbind, "metrics", self.metrics, create=True),
            patch.object(openbind, "pilot_rank", self.pilot, create=True),
            patch.multiple(
                rerun,
                create=True,
                validate_bmm_pair=validate,
                BMM_RANK=rerun.sha(entry),
                BMM_FAST=rerun.sha(Path(bmm_pack_fast.__file__)),
            ),
        ):
            for changes in (
                dict(MODE="markers"),
                dict(STOP="205"),
                dict(OF3_OBSERVE="other"),
            ):
                with (
                    self.subTest(changes=changes),
                    patch.dict(os.environ, changes),
                    self.assertRaises(ValueError),
                ):
                    runpy.run_path(str(entry), run_name="__main__")
            with (
                patch.object(rerun, "BMM_RANK", "0" * 64),
                self.assertRaises(ValueError),
            ):
                runpy.run_path(str(entry), run_name="__main__")
            validate.reset_mock()
            runpy.run_path(str(entry), run_name="__main__")
            validate.assert_called_once_with({})
        self.check_resources()


class Coverage(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rank in range(8):
            path = self.folder / f"rank-{rank}"
            path.mkdir()
            (path / "resource-check.json").write_text(
                json.dumps(record(rank, 200)["resources"])
            )

    def pack(self):
        for rank in range(8):
            path = self.folder / f"rank-{rank}/bmm-coverage.json"
            path.write_text(json.dumps(rows(rank)))
        return path

    def test_totals(self):
        stock = bmm_rank.coverage(self.folder, False)
        self.assertEqual(
            stock,
            dict(
                ranks=8,
                updates=200,
                snapshots=24,
                rank_updates=0,
                packed_products=0,
                packed_operands=0,
            ),
        )
        with self.assertRaises(ValueError):
            bmm_rank.coverage(self.folder, True)
        self.pack()
        self.assertEqual(
            bmm_rank.coverage(self.folder, True),
            dict(
                stock, rank_updates=1600, packed_products=51200, packed_operands=102400
            ),
        )
        with self.assertRaises(ValueError):
            bmm_rank.coverage(self.folder, False)

    def test_bad_proofs(self):
        path = self.pack()
        valid = rows(7)
        for bad in (
            valid[:-1],
            valid[::-1],
            valid + [valid[-1]],
            [*valid[:-1], dict(valid[-1], rank=6)],
            [*valid[:-1], dict(valid[-1], step=400.0)],
            [*valid[:-1], dict(valid[-1], extra=True)],
            [*valid[:-1], dict(valid[-1], proof=dict(example(), packed_operands=62))],
        ):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                bmm_rank.coverage(self.folder, True)

    def test_resources_and_extras(self):
        for extra in ("rank-0/receiver.json", "rank-1/bmm-203.json", "rank-8"):
            path = self.folder / extra
            path.touch()
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                bmm_rank.coverage(self.folder, False)
            path.unlink()
        path = self.folder / "rank-1/resource-check.json"
        path.write_text(json.dumps(record(1, 44)["resources"]))
        with self.assertRaises(ValueError):
            bmm_rank.coverage(self.folder, False)

    def test_links(self):
        path = self.pack()
        for item in (path, path.with_name("resource-check.json"), path.parent):
            source = item.rename(self.folder / "saved")
            item.symlink_to(source)
            with self.subTest(item=item.name), self.assertRaises(ValueError):
                bmm_rank.coverage(self.folder, True)
            item.unlink()
            source.rename(item)


if __name__ == "__main__":
    unittest.main()
