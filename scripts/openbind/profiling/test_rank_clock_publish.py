"""Local-only checks of the publication timing observer and storage switch."""

import io
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_publish as timing


def example(rank, trial, size=4096):
    """Anonymous two-arm fixture suitable for a standard-library report test."""
    before = 20 if rank else (300 if trial else 500)
    row = dict(
        version=1,
        rank=rank,
        trial=trial,
        world=8,
        step=10,
        saves=1,
        barriers=1,
        before_barrier_ns=before,
        barrier_ns=10 + rank,
        after_barrier_ns=2,
        total_ns=before + 12 + rank,
    )
    if not rank:
        row.update(bytes=size, atomic_ns=before - 20, serialize_ns=100)
        if trial:
            row["local"] = dict(
                version=1,
                bytes=size,
                write_calls=1,
                dir_synced=1,
                total_ns=10 * len(timing.local_save.PHASES),
                **dict.fromkeys(timing.local_save.PHASES, 10),
            )
        else:
            row["control"] = dict(write_ns=100, exit_ns=40, commit_ns=180)
    return timing.validate(row, rank, trial)


def fake(rank=0, fault=None):
    calls = []

    def save(obj, buffer):
        calls.append("serialize")
        if fault == "save":
            raise RuntimeError("save failed")
        buffer.write(b"payload")

    class Opener:
        autocommit = False
        closed = False

        def write(self, data):
            calls.append("write")
            return len(data) - int(fault == "short")

        def __exit__(self, *args):
            calls.append("exit")
            self.closed = True

        def commit(self):
            calls.append("commit")
            if fault == "commit":
                raise RuntimeError("commit failed")

    def atomic(checkpoint, filepath):
        buf = io.BytesIO()
        torch.save(checkpoint, buf)
        file = Opener()
        file.path = str(filepath)
        file.write(buf.getvalue())
        if fault != "no_exit":
            file.__exit__(None, None, None)
        file.commit()

    torch = SimpleNamespace(save=save)
    torch_io = SimpleNamespace(_atomic_save=atomic)

    class Trainer:
        global_step = 10
        global_rank = rank
        world_size = 8
        strategy = SimpleNamespace(barrier=lambda *args: calls.append(args))

        def save_checkpoint(self, filepath, weights_only=None, storage_options=None):
            if (not rank and fault != "skip") or fault == "peer_write":
                torch_io._atomic_save({}, filepath)
            if fault != "no_barrier":
                tag = "other" if fault == "tag" else "Trainer.save_checkpoint"
                self.strategy.barrier(tag)
            if fault == "twice":
                self.strategy.barrier("Trainer.save_checkpoint")

    return (Trainer, torch_io, torch, Opener), calls


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.run = self.root / "run"
        self.run.mkdir(mode=0o700)
        self.folder = self.run / "checkpoints"
        self.folder.mkdir(mode=0o700)
        self.target = self.folder / "1-10.ckpt"

    @contextmanager
    def observed(self, runtime, rank=0, trial=False):
        trainer, torch_io, torch, opener = runtime
        setup = []
        pilot = SimpleNamespace(
            _configure_torch_backend=lambda: setup.append("backend")
        )

        def imports():
            self.assertEqual(setup, ["backend"])
            setup.append("imports")
            return runtime

        def methods():
            return (
                pilot._configure_torch_backend,
                trainer.save_checkpoint,
                torch_io._atomic_save,
                torch.save,
                opener.write,
                opener.__exit__,
                opener.commit,
            )

        original = methods()
        with (
            patch.object(timing, "_pilot", return_value=pilot),
            patch.object(timing, "_imports", side_effect=imports),
        ):
            try:
                with timing.observe(rank, trial, self.run) as probe:
                    self.assertEqual(methods()[1:], original[1:])
                    with self.assertRaises(ValueError):
                        probe.result()
                    with (
                        self.assertRaises(ValueError),
                        timing.observe(rank, trial, self.run),
                    ):
                        self.fail("Nested observer")
                    pilot._configure_torch_backend()
                    self.assertEqual(setup, ["backend", "imports"])
                    yield probe
            finally:
                self.assertEqual(methods(), original)

    def test_barrier_and_nested_intervals(self):
        runtime, calls = fake()
        trainer = runtime[0]()
        original = trainer.strategy.barrier
        with (
            patch.object(timing, "perf_counter_ns", side_effect=count(10**15, 7)),
            self.observed(runtime) as probe,
        ):
            trainer.save_checkpoint(str(self.target), False)
            self.assertIs(trainer.strategy.barrier, original)
            trainer.strategy.barrier()
            with self.assertRaises(ValueError):
                probe.result()
        row = probe.result()
        self.assertEqual(
            calls,
            ["serialize", "write", "exit", "commit", ("Trainer.save_checkpoint",), ()],
        )
        self.assertEqual(row["control"], dict(write_ns=7, exit_ns=7, commit_ns=7))
        self.assertEqual(row["bytes"], 7)
        self.assertEqual(row["atomic_ns"], 9 * 7)
        self.assertEqual(row["serialize_ns"], 7)
        self.assertEqual(row["barrier_ns"], 7)
        self.assertEqual(row["total_ns"], 13 * 7)
        self.assertTrue(all(type(v) is dict or v < 100 for v in row.values()))

    def test_all_peers_measure_only_save_and_barrier(self):
        for rank in range(1, 8):
            for trial in (False, True):
                runtime, calls = fake(rank)
                with self.observed(runtime, rank, trial) as probe:
                    runtime[0]().save_checkpoint(self.target)
                self.assertEqual(calls, [("Trainer.save_checkpoint",)])
                row = probe.result()
                self.assertEqual(row.keys(), timing.COMMON)
                self.assertIs(timing.validate(row, rank, trial), row)

    def test_invalid_sequence_and_original_errors(self):
        for fault in ("skip", "no_barrier", "twice", "tag", "short", "no_exit"):
            runtime, calls = fake(fault=fault)
            with (
                self.subTest(fault=fault),
                self.assertRaises(ValueError),
                self.observed(runtime),
            ):
                runtime[0]().save_checkpoint(self.target)
            if fault in ("skip", "short", "no_exit"):
                self.assertEqual(calls[-1], ("Trainer.save_checkpoint",))
        for trial, fault in ((False, "save"), (True, "save"), (False, "commit")):
            runtime, calls = fake(fault=fault)
            with (
                self.assertRaisesRegex(RuntimeError, fault + " failed"),
                self.observed(runtime, trial=trial) as probe,
            ):
                runtime[0]().save_checkpoint(self.target)
            self.assertNotIn(("Trainer.save_checkpoint",), calls)
            with self.assertRaises(ValueError):
                probe.result()
        runtime, _ = fake(1, "peer_write")
        with self.assertRaises(ValueError), self.observed(runtime, rank=1, trial=True):
            runtime[0]().save_checkpoint(self.target)
        self.assertFalse(self.target.exists())
        runtime, _ = fake()
        with self.assertRaises(ValueError), self.observed(runtime):
            pass
        with self.assertRaises(ValueError), self.observed(runtime):
            runtime[0]().save_checkpoint(self.target)
            runtime[0]().save_checkpoint(self.target)

    def test_private_fresh_target_only(self):
        for role in (False, True):
            for bad in (
                self.folder / "last.ckpt",
                self.folder / "1-10-v1.ckpt",
                self.run / "1-10.ckpt",
                str(self.folder) + "/../checkpoints/1-10.ckpt",
            ):
                runtime, calls = fake()
                with self.assertRaises(ValueError), self.observed(runtime, trial=role):
                    runtime[0]().save_checkpoint(bad)
                self.assertFalse(calls)
            with self.assertRaises(ValueError), self.observed(runtime, trial=role):
                self.target.write_bytes(b"existing")
                runtime[0]().save_checkpoint(self.target)
            self.assertEqual(self.target.read_bytes(), b"existing")
            self.target.unlink()
        for directory in (self.folder, self.run):
            directory.chmod(0o755)
            with self.assertRaises(ValueError), timing.observe(0, True, self.run):
                self.fail("Accepted a public directory")
            directory.chmod(0o700)
        stale = self.folder / "last.ckpt"
        stale.symlink_to("missing")
        with self.assertRaises(ValueError), timing.observe(0, False, self.run):
            self.fail("Accepted a stale link")
        stale.unlink()
        self.folder.rmdir()
        self.folder.symlink_to(self.root)
        with self.assertRaises(ValueError), timing.observe(0, True, self.run):
            self.fail("Accepted an indirect checkpoint directory")

    def test_numeric_validation(self):
        for trial in (False, True):
            for rank in range(8):
                row = json.loads(json.dumps(example(rank, trial)))
                self.assertIs(timing.validate(row, rank, trial), row)
                for update in (
                    dict(rank=False),
                    dict(version=True),
                    dict(step=11),
                    dict(world=1),
                    dict(trial=int(trial)),
                    dict(barriers=2),
                    dict(saves=0),
                    dict(barrier_ns=0),
                    dict(after_barrier_ns=-1),
                    dict(total_ns=9999),
                    dict(raw="private"),
                ):
                    with self.assertRaises(ValueError):
                        timing.validate(row | update, rank, trial)
                for k in row:
                    with self.assertRaises(ValueError):
                        timing.validate(
                            {a: b for a, b in row.items() if a != k}, rank, trial
                        )
                with self.assertRaises(ValueError):
                    timing.validate(row, rank, not trial)
                if rank:
                    with self.assertRaises(ValueError):
                        timing.validate(row | dict(bytes=4), rank, trial)
            row = example(0, trial)
            for changes in (
                dict(bytes=0),
                dict(atomic_ns=10000),
                dict(atomic_ns=1),
                dict(serialize_ns=0),
                dict(serialize_ns=row["atomic_ns"]),
                dict(local=dict(row["local"], bytes=123))
                if trial
                else dict(control=dict(row["control"], exit_ns=True)),
            ):
                with self.assertRaises(ValueError):
                    timing.validate(row | changes, 0, trial)

    @unittest.skipUnless(find_spec("pytorch_lightning"), "optional Lightning runtime")
    def test_installed_lightning_checkpoint_and_link(self):
        with (
            patch.dict(
                os.environ, XDG_CACHE_HOME=str(self.root), MPLCONFIGDIR=str(self.root)
            ),
            patch.object(tempfile, "tempdir", str(self.root)),
        ):
            import torch
            from lightning_fabric.plugins.io.torch_io import TorchCheckpointIO
            from pytorch_lightning.callbacks import ModelCheckpoint

            runtime = timing._imports()
            payload = dict(step=10, private=torch.arange(8))
            for trial in (False, True):
                calls = []
                trainer = SimpleNamespace(
                    model=object(),
                    is_global_zero=True,
                    world_size=8,
                    global_rank=0,
                    global_step=10,
                    _checkpoint_connector=SimpleNamespace(
                        dump_checkpoint=lambda *_: payload
                    ),
                    profiler=SimpleNamespace(profile=lambda *_: nullcontext()),
                    strategy=SimpleNamespace(
                        barrier=lambda *a, calls=calls: calls.append(a),
                        save_checkpoint=TorchCheckpointIO().save_checkpoint,
                    ),
                )
                target = str(self.target)
                link = self.folder / "last.ckpt"
                with (
                    patch.object(
                        timing.local_save, "publish", wraps=timing.local_save.publish
                    ) as local,
                    self.observed(runtime, trial=trial) as probe,
                ):
                    runtime[0].save_checkpoint(trainer, target, False)
                    ModelCheckpoint._link_checkpoint(trainer, target, str(link))
                row = probe.result()
                self.assertEqual(local.call_count, int(trial))
                self.assertEqual(calls, [("Trainer.save_checkpoint",), ()])
                self.assertEqual(row["bytes"], self.target.stat().st_size)
                self.assertIn("local" if trial else "control", row)
                self.assertNotIn("private", json.dumps(row))
                self.assertEqual(os.readlink(link), self.target.name)
                self.assertEqual(set(self.folder.iterdir()), {self.target, link})
                loaded = torch.load(link, map_location="cpu", weights_only=True)
                self.assertTrue(torch.equal(loaded["private"], payload["private"]))
                link.unlink()
                self.target.unlink()


if __name__ == "__main__":
    unittest.main()
