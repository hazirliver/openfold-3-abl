"""CPU-only receiver and rank callback tests for the ordered additions pair."""

import json
import os
import shutil
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import queue_thread, rerun
from scripts.openbind.profiling import stack_adds_pair_rank as worker
from scripts.openbind.profiling.test_adds_fast import example as proof
from scripts.openbind.profiling.test_queue_thread import record


def example(rank, mode):
    return [dict(step=s, rank=rank, proof=proof(mode)) for s in range(201, 401)]


class ReceiptTest(unittest.TestCase):
    def test_both_arms(self):
        for mode in ("original", "fused"):
            for rank in range(8):
                rows = json.loads(json.dumps(example(rank, mode)))
                totals = dict(
                    updates=200,
                    forward=4800,
                    recompute=4800,
                    original=0,
                    strided=0,
                    contiguous=0,
                    fused=0,
                )
                totals[mode] = 9600
                self.assertEqual(worker.validate(rows, rank, mode), totals)

    def test_reject_omissions_and_role_changes(self):
        rows = example(1, "fused")
        for rank, mode in (
            (True, "fused"),
            (0, "fused"),
            (1, "original"),
            (1, "contiguous"),
        ):
            with self.assertRaises(ValueError):
                worker.validate(rows, rank, mode)
        for bad in (rows[:-1], rows[::-1], rows + rows, (), None):
            with self.assertRaises(ValueError):
                worker.validate(bad, 1, "fused")
        for change in (
            dict(step=201.0),
            dict(rank=True),
            dict(rank=2),
            dict(extra=1),
            dict(proof=proof("original")),
            dict(proof=dict(proof("fused"), recompute=23)),
            dict(proof=dict(proof("fused"), original=1, fused=47)),
        ):
            with self.assertRaises(ValueError):
                worker.validate([dict(rows[0], **change), *rows[1:]], 1, "fused")


class RoleTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base = root / "candidate"
        tools = base / "src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        source = Path(worker.__file__)
        for file in (source, *rerun.adds_files(source.parent, control=True)):
            shutil.copyfile(file, tools / file.name)
        self.enterContext(patch.object(worker, "__file__", str(tools / source.name)))
        self.plan = dict(
            adds_rank_sha256=rerun.sha(source),
            adds_fast_sha256=rerun.sha(Path(worker.adds_fast.__file__)),
            receiver_sha256=rerun.RECEIVER_SHA256,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
        )
        (root / "plan.json").write_text(json.dumps(self.plan))
        self.pair = SimpleNamespace(
            KEYS=("candidate-adds-original", "candidate-adds-fused"),
            validate_plan=Mock(),
        )
        self.enterContext(
            patch.object(profiling, "stack_adds_pair", self.pair, create=True)
        )
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        (base / "plan").mkdir()
        self.paths = {}
        for key, job in zip(self.pair.KEYS, ("9001", "9002"), strict=True):
            folder = base / f"turbo-768-off.{job}"
            folder.mkdir()
            run = base / "runs" / f"compare-turbo-768-{job}"
            run.mkdir(parents=True)
            path = run / "runner.yaml"
            path.touch()
            (folder / "run").write_text(str(run))
            (base / "plan" / key).write_text(str(folder) + "\n")
            env = dict(
                PAIR_ROOT=str(root),
                RUN_KEY=key,
                ATTEMPT=str(folder),
                C=str(base),
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                OF3_AUDIT_RANKS="8",
                OF3_OBSERVE=str(root / "observations" / key),
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
                SLURM_JOB_ID=job,
                SLURM_PROCID="7",
                SLURM_LOCALID="7",
                RUNTIME="8399",
                PARENT="parent-cueq-384-8051",
                TORCHINDUCTOR_COMPILE_THREADS="2",
            )
            self.paths[key] = env, folder, path

    def test_binds_same_snapshot_to_distinct_attempts(self):
        for key, (env, folder, path) in self.paths.items():
            os.environ.update(env)
            self.assertEqual(
                worker.role(path), (folder, 7, key.removeprefix("candidate-adds-"))
            )
            self.pair.validate_plan.assert_called_with(self.plan)
            other = next(env for name, (env, _, _) in self.paths.items() if name != key)
            for change in (
                dict(RUN_KEY=other["RUN_KEY"], OF3_OBSERVE=other["OF3_OBSERVE"]),
                dict(RUN_KEY="candidate-receive"),
                dict(C=str(folder)),
                dict(STOP="205"),
                dict(MODE="markers"),
                dict(OF3_REPLAY="1"),
                dict(OF3_OUTER_ONLY="1"),
                dict(SLURM_NTASKS="16"),
                dict(OF3_NODES="2"),
                dict(SLURM_LOCALID="0"),
                dict(SLURM_JOB_ID=other["SLURM_JOB_ID"]),
                dict(TORCHINDUCTOR_COMPILE_THREADS="1"),
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(os.environ, change),
                    self.assertRaises(ValueError),
                ):
                    worker.role(path)
            with self.assertRaises(ValueError):
                worker.role(path.with_name("wrong.yaml"))

    def test_reject_helper_change(self):
        env, _, path = self.paths["candidate-adds-original"]
        os.environ.update(env)
        (Path(worker.__file__).parent / "verify_adds_control.py").write_text("changed")
        with self.assertRaises(ValueError):
            worker.role(path)


class PilotTest(unittest.TestCase):
    def exercise(self, mode, rank, fault=None):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "runner.yaml"
        directory = folder / f"rank-{rank}"
        dest = directory / "adds-counts.json"
        receiver = Mock()
        expected = record(rank, 200)
        receiver.receipt.return_value = expected["deliveries"]
        tracker = Mock()
        tracker.receipt.side_effect = lambda: proof(mode)
        if fault == "close":
            tracker.close.side_effect = ValueError("close")
        trainer = SimpleNamespace(
            world_size=8, global_step=200, global_rank=rank, local_rank=rank
        )
        module = SimpleNamespace(model=object())

        class Metrics:
            observer = object()
            warmup = 20

            def on_fit_start(self, trainer, module):
                pass

            def on_train_start(self, trainer, module):
                self.step = trainer.global_step

            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                self.step = trainer.global_step

        metrics = SimpleNamespace(UpdateMetrics=Metrics)

        def pilot(arg):
            self.assertEqual(arg, path)
            callback = metrics.UpdateMetrics()
            callback.on_fit_start(trainer, module)
            callback.on_train_start(trainer, module)
            install.assert_called_once_with(module.model, mode, crop=768)
            for idx in range(200):
                trainer.global_step += 1
                if idx == 199 and fault == "step":
                    trainer.global_step -= 1
                callback.on_train_batch_end(trainer, module, None, None, idx)
            self.assertFalse(dest.exists())
            if fault == "train":
                raise ValueError("training interrupted after last update")

        with (
            patch.object(worker, "role", return_value=(folder, rank, mode)),
            patch.object(worker.adds_fast, "install", return_value=tracker) as install,
            patch.object(
                queue_thread, "training_prefix", return_value=nullcontext(receiver)
            ) as scope,
            patch.object(queue_thread, "usage", side_effect=expected["resources"]),
            self.assertRaises(ValueError) if fault else nullcontext(),
        ):
            worker.run(path, SimpleNamespace(main=pilot), metrics)
        scope.assert_called_once_with(rank, count=200)
        receiver.attach.assert_called_once_with(trainer)
        self.assertIs(metrics.UpdateMetrics, Metrics)
        tracker.remove.assert_called()
        if fault:
            self.assertFalse(dest.exists())
            return
        tracker.close.assert_called_once_with()
        self.assertEqual(json.loads(dest.read_bytes()), example(rank, mode))
        self.assertEqual(
            json.loads((directory / "receiver.json").read_bytes()), expected
        )
        self.assertEqual(
            json.loads((directory / "resource-check.json").read_bytes()),
            expected["resources"],
        )

    def test_both_use_receiver(self):
        self.exercise("original", 0)
        self.exercise("fused", 7)

    def test_no_receipt_on_failure(self):
        for fault in ("train", "step", "close"):
            with self.subTest(fault=fault):
                self.exercise("fused", 7, fault)
