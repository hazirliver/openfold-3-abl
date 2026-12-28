"""Offline rank lifecycle tests with fake trainer state and no devices."""

import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from functools import cached_property
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock as rc


def fake(rank=0, *, world=8, fail=None, stop=400):
    calls = []
    pilot = SimpleNamespace(_configure_torch_backend=lambda: calls.append("backend"))

    class Runner:
        @cached_property
        def lightning_module(self):
            calls.append("model")
            return object()

        @cached_property
        def trainer(self):
            return Trainer()

        def setup(self):
            calls.append("setup")

    class Connector:
        def _restore_modules_and_callbacks(self, path):
            self.resume_start(path)

        def resume_start(self, path):
            calls.append("read")

        def restore_training_state(self):
            calls.append("restore")

        def resume_end(self):
            calls.append("resume_end")

        def dump_checkpoint(self, weights_only):
            return {"step": 400}

    class Metrics:
        def on_train_epoch_start(self, trainer, module):
            calls.append("start")

        def on_train_epoch_end(self, trainer, module):
            calls.append("end")

    class File:
        def write(self, value):
            calls.append("write")
            return len(value)

        def commit(self):
            calls.append("commit")
            if fail == "commit":
                raise OSError("write failed")

    class Checkpoint:
        @staticmethod
        def _link_checkpoint(trainer, filepath, linkpath):
            if trainer.is_global_zero:
                calls.append("link")
            trainer.strategy.barrier()

    class Strategy:
        def barrier(self, name=None):
            calls.append(("barrier", name))

        def save_checkpoint(self, checkpoint, filepath, **kwargs):
            if rank == 0:
                f = File()
                f.write(checkpoint)
                f.commit()

    class Trainer:
        world_size = world
        is_global_zero = rank == 0
        global_rank = rank
        global_step = stop // 2 + int(fail == "start")
        current_epoch = 1
        max_epochs = 2
        checkpoint = Checkpoint
        strategy = Strategy()
        _checkpoint_connector = Connector()

        def fit(self, module, filepath="private-name", linkpath="private-link"):
            c = self._checkpoint_connector
            c._restore_modules_and_callbacks("private-parent")
            c.restore_training_state()
            c.resume_end()
            callback = Metrics()
            callback.on_train_epoch_start(self, module)
            self.strategy.barrier("unrelated")
            self.global_step = stop
            callback.on_train_epoch_end(self, module)
            self.save_checkpoint(filepath)
            if fail != "link":
                self.checkpoint()._link_checkpoint(self, filepath, linkpath)
            self._teardown()
            return 42

        def save_checkpoint(self, filepath):
            state = self._checkpoint_connector.dump_checkpoint(False)
            self.strategy.save_checkpoint(state, filepath)
            self.strategy.barrier("Trainer.save_checkpoint")
            if fail == "duplicate":
                self.strategy.barrier("Trainer.save_checkpoint")

        def _teardown(self):
            calls.append("teardown")

    return pilot, (Runner, Trainer, Connector, Metrics, Checkpoint, File), calls


def exercise(pilot, targets, rank=0, early=True, stop=400, **kwargs):
    runner = targets[0]()
    with (
        patch.object(rc, "_imports", return_value=targets),
        rc.observe(rank, stop=stop) as clock,
    ):
        clock.attach(pilot)
        pilot._configure_torch_backend()
        if early:
            _ = runner.lightning_module
        runner.setup()
        result = runner.trainer.fit(runner.lightning_module, **kwargs)
    return result, clock.receipt


def example(rank=0, world=8, stop=400):
    pilot, targets, _ = fake(rank, world=world, stop=stop)
    with patch.object(rc, "perf_counter_ns", side_effect=count(10**15, 73)):
        return exercise(pilot, targets, rank, stop=stop)[1]


class RankClockTests(unittest.TestCase):
    def test_one_fit_and_no_extra_barriers(self):
        for rank in (0, 7):
            pilot, targets, calls = fake(rank)
            original = pilot._configure_torch_backend
            runner, trainer, connector, _, checkpoint, opener = targets
            prop, io = runner.trainer.func, opener.commit
            old_link = vars(checkpoint)["_link_checkpoint"]
            result, row = exercise(pilot, targets, rank, early=rank == 0)
            self.assertEqual(result, 42)
            self.assertIs(rc.validate(row, rank), row)
            self.assertEqual(tuple(row["phases_ns"]), rc.PHASES)
            self.assertEqual(sum(row["phases_ns"].values()), row["elapsed_ns"])
            self.assertNotIn("private", json.dumps(row))
            self.assertEqual(calls.count("model"), 1)
            self.assertEqual(calls.count("commit"), int(rank == 0))
            self.assertEqual("commit" in row["details_ns"], rank == 0)
            self.assertEqual(
                [item[1] for item in calls if isinstance(item, tuple)],
                ["unrelated", "Trainer.save_checkpoint", None],
            )
            self.assertIs(pilot._configure_torch_backend, original)
            self.assertIs(vars(checkpoint)["_link_checkpoint"], old_link)
            self.assertIs(runner.trainer.func, prop)
            self.assertIs(opener.commit, io)
            self.assertNotIn("barrier", vars(trainer.strategy))
            self.assertNotIn("dump_checkpoint", vars(trainer._checkpoint_connector))
            self.assertIsInstance(trainer._checkpoint_connector, connector)

    def test_no_receipt_on_exception_and_restore(self):
        pilot, targets, _ = fake(fail="commit")
        runner, trainer, _, _, _, opener = targets
        old = trainer.save_checkpoint, opener.commit
        with (
            patch.object(rc, "_imports", return_value=targets),
            self.assertRaises(OSError),
            rc.observe(0) as clock,
        ):
            clock.attach(pilot)
            pilot._configure_torch_backend()
            runner().trainer.fit(None)
        self.assertIsNone(clock.receipt)
        self.assertEqual((trainer.save_checkpoint, opener.commit), old)
        self.assertNotIn("barrier", vars(trainer.strategy))
        self.assertNotIn("dump_checkpoint", vars(trainer._checkpoint_connector))

    def test_missing_or_extra_calls_rejected_after_teardown(self):
        for fault in ("start", "link", "duplicate"):
            pilot, targets, calls = fake(fail=fault)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                exercise(pilot, targets)
            self.assertEqual(calls[-1], "teardown")

    def test_strict_numeric_allowlist(self):
        row = example()
        self.assertNotIn(str(10**15), json.dumps(row))
        phases, details = row["phases_ns"], row["details_ns"]
        for bad in (
            dict(job=1),
            dict(rank=False),
            dict(world=4),
            dict(elapsed_ns=row["elapsed_ns"] + 1),
            dict(phases_ns=dict(phases, link=1.0)),
            dict(phases_ns=dict(phases, private=1)),
            dict(details_ns=dict(details, commit=10**14)),
            dict(details_ns=dict(details, trainer=0)),
            dict(details_ns={k: v for k, v in details.items() if k != "write"}),
        ):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                rc.validate({**row, **bad}, 0)
        with self.assertRaises(ValueError):
            rc.validate(dict(row, rank=1), 1)

    def test_five_step_replay_requires_full_context(self):
        row = example(0, stop=10)
        self.assertIs(rc.validate(row, 0, stop=10), row)
        self.assertEqual((row["start"], row["stop"]), (5, 10))
        with self.assertRaises(ValueError):
            rc.validate(row, 0)
        for change in (dict(start=0), dict(stop=400), dict(world=16)):
            with self.assertRaises(ValueError):
                rc.validate({**row, **change}, 0, stop=10)
        for bad in (5, 200, 10.0):
            with self.assertRaises(ValueError):
                example(0, stop=bad)
        pilot, targets, _ = fake(stop=10)
        targets[1].max_epochs = 3
        with self.assertRaises(ValueError):
            exercise(pilot, targets, stop=10)

    def test_rank_set_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [example(rank, 16) for rank in range(16)]
            for r, row in enumerate(rows):
                path = root / f"rank-{r}/rank-clock.json"
                path.parent.mkdir()
                path.write_text(json.dumps(row))
            self.assertEqual(rc.read(root, 16), rows)
            with self.assertRaises(ValueError):
                rc.read(root, 8)
            path.write_text(json.dumps(rows[2]))
            with self.assertRaises(ValueError):
                rc.read(root, 16)
            path.unlink()
            with self.assertRaises(ValueError):
                rc.read(root, 16)
            copy = root / "private-file"
            copy.write_text(json.dumps(rows[-1]))
            path.symlink_to(copy)
            with self.assertRaisesRegex(ValueError, "^Invalid rank clock evidence$"):
                rc.read(root, 16)

    @unittest.skipUnless(find_spec("pytorch_lightning"), "optional Lightning runtime")
    def test_installed_checkpoint_io(self):
        # Exercise the real Lightning publication methods on an integer-only
        # checkpoint with fake strategy barriers and no distributed process.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp),
        ):
            from lightning_fabric.plugins.io.torch_io import TorchCheckpointIO

            _, live, _, _, callback, opener = rc._imports()
            pilot, targets, calls = fake()
            runner, trainer, connector, metrics, _, _ = targets
            trainer.model = object()
            trainer.profiler = SimpleNamespace(profile=lambda name: nullcontext())
            trainer.strategy.save_checkpoint = TorchCheckpointIO().save_checkpoint
            trainer.save_checkpoint = live.save_checkpoint
            trainer.checkpoint = callback
            target = Path(tmp) / "epoch.ckpt"
            link = Path(tmp) / "last.ckpt"
            _, row = exercise(
                pilot,
                (runner, trainer, connector, metrics, callback, opener),
                filepath=str(target),
                linkpath=str(link),
            )
            self.assertGreater(target.stat().st_size, 0)
            self.assertEqual(os.readlink(link), target.name)
            self.assertGreater(row["details_ns"]["commit"], 0)
            self.assertEqual(calls[-1], "teardown")


if __name__ == "__main__":
    unittest.main()
