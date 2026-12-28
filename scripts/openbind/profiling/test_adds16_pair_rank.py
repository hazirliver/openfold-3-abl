"""Exercise the staged addition callbacks and two-node receiver without CUDA."""

import json
import os
import shutil
import tempfile
import unittest
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import adds16_pair_rank as worker
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.test_adds_fast import example as proof
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack_adds_pair_rank import example
from scripts.openbind.profiling.zip16_receive_prepare import expand_rank_guards


class Receipts(unittest.TestCase):
    def test_all_ranks(self):
        for mode in ("original", "fused"):
            for rank in range(16):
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
                self.assertEqual(
                    worker.validate(example(rank, mode), rank, mode), totals
                )

    def test_rank_and_branch_binding(self):
        rows = example(15, "fused")
        for rank, mode in (
            (7, "fused"),
            (15.0, "fused"),
            (15, "original"),
            (16, "fused"),
            (15, "strided"),
        ):
            with self.assertRaises(ValueError):
                worker.validate(rows, rank, mode)
        for bad in (rows[::-1], rows[1:], rows + rows, example(15, "original")):
            with self.assertRaises(ValueError):
                worker.validate(bad, 15, "fused")
        for change in (
            dict(step=201.0),
            dict(rank=15.0),
            dict(extra=1),
            dict(proof=proof("original")),
            dict(proof=proof("fused") | dict(recompute=23)),
            dict(proof=proof("fused") | dict(fused=47, original=1)),
        ):
            with self.assertRaises(ValueError):
                worker.validate([rows[0] | change, *rows[1:]], 15, "fused")


class Worker(unittest.TestCase):
    def setUp(self):
        root = self.root = Path(
            self.enterContext(tempfile.TemporaryDirectory())
        ).resolve()
        base = self.base = root / "candidate"
        tools = self.tools = base / "src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        entry = "adds16_pair_rank.py"
        for name in (*delivery.PINS, entry, "adds_fast.py"):
            shutil.copyfile(rerun.HERE / name, tools / name)
        shutil.copyfile(
            rerun.HERE / "stack_adds_pair_rank.py", tools / "adds16_callbacks.py"
        )
        expand_rank_guards(tools / "queue_thread.py", tools / "receive_rank.py")
        delivery.check_files(tools)
        for name in ("queue_thread", "receive_rank", "adds16_callbacks"):
            spec = spec_from_file_location(
                f"{profiling.__name__}.{name}", tools / f"{name}.py"
            )
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            self.enterContext(patch.object(profiling, name, module, create=True))
        self.enterContext(patch.object(worker, "__file__", tools / entry))
        self.enterContext(
            patch.object(worker.adds_fast, "__file__", tools / "adds_fast.py")
        )
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.plan = dict(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL])
        (root / "plan.json").write_text(json.dumps(self.plan))
        self.pair = SimpleNamespace(
            KEYS=("candidate-scale-original", "candidate-scale-fused"),
            RANKS=delivery.RANKS,
            ENTRY=entry,
            rerun=rerun,
            read=delivery.read,
            require=delivery.require,
            compare_runs=delivery.compare_runs,
            check_files=delivery.check_files,
            validate_plan=Mock(),
        )
        self.enterContext(
            patch.object(profiling, "adds16_pair", self.pair, create=True)
        )
        (base / "plan").mkdir()
        for job, key in enumerate(reversed(self.pair.KEYS), 100):
            folder = base / f"turbo-768-off.{job}"
            folder.mkdir()
            run = base / f"runs/compare-turbo-768-{job}"
            run.mkdir(parents=True)
            (run / "runner.yaml").touch()
            (folder / "run").write_text(str(run))
            (base / "plan" / key).write_text(str(folder))

    def select(self, mode, rank):
        key = f"candidate-scale-{mode}"
        job = "100" if mode == "fused" else "101"
        folder = self.base / f"turbo-768-off.{job}"
        os.environ.update(
            PAIR_ROOT=str(self.root),
            RUN_KEY=key,
            ATTEMPT=str(folder),
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            MODE="off",
            STOP="400",
            OF3_NODES="2",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_JOB_ID=job,
            SLURM_LOCALID=str(rank % 8),
            SLURM_NODEID=str(rank // 8),
            SLURM_PROCID=str(rank),
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            C=str(self.base),
            OF3_OBSERVE=str(self.root / "observations" / key),
        )
        return folder, self.base / f"runs/compare-turbo-768-{job}/runner.yaml"

    def test_role(self):
        for mode in ("fused", "original"):
            for rank in (0, 7, 8, 15):
                folder, path = self.select(mode, rank)
                self.assertEqual(worker.role(path), (folder, rank, mode))
                self.pair.validate_plan.assert_called_with(self.plan)
        for change in (
            dict(SLURM_NODEID="0"),
            dict(SLURM_LOCALID="15"),
            dict(SLURM_JOB_ID="100"),
            dict(SLURM_NTASKS="8"),
            dict(OF3_NODES="1"),
            dict(OF3_TRAIN_SEED="43"),
            dict(OF3_REPLAY="1"),
            dict(OF3_OUTER_ONLY="1"),
            dict(STOP="205"),
            dict(MODE="markers"),
            dict(C=str(self.root / "baseline")),
            dict(
                RUN_KEY="candidate-scale-fused",
                OF3_OBSERVE=str(self.root / "observations/candidate-scale-fused"),
            ),
        ):
            with (
                self.subTest(change=change),
                patch.dict(os.environ, change),
                self.assertRaises(ValueError),
            ):
                worker.role(path)
        with self.assertRaises(ValueError):
            worker.role(path.with_name("other.yaml"))
        (self.tools / "queue_thread.py").write_text("changed")
        with self.assertRaises(ValueError):
            worker.role(path)

    def test_stock_optimizer(self):
        _, path = self.select("fused", 8)
        for plan in (
            self.plan | dict(receiver_loop=True),
            dict(expected_calls=self.plan["expected_calls"] + [rerun.CLIP_CALL]),
        ):
            (self.root / "plan.json").write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                worker.role(path)

    def exercise(self, rank, mode, fault=None):
        folder, path = self.select(mode, rank)
        directory = folder / f"rank-{rank}"
        dest = directory / "adds-counts.json"
        queue = profiling.queue_thread
        callbacks = profiling.adds16_callbacks
        original = callbacks.role, callbacks.validate
        expected = record(rank, 200)
        receiver = Mock()
        receiver.receipt.return_value = expected["deliveries"]
        trainer = SimpleNamespace(
            world_size=8 if fault == "world" else 16,
            global_rank=rank,
            local_rank=rank % 8,
            global_step=200,
        )
        module = SimpleNamespace(model=object())
        tracker = Mock()
        tracker.receipt.side_effect = lambda: proof(mode)
        if fault == "close":
            tracker.close.side_effect = ValueError("unfinished")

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
                if fault == "skip" and idx == 199:
                    trainer.global_step += 1
                callback.on_train_batch_end(trainer, module, None, None, idx)
            self.assertFalse(dest.exists())
            if fault == "train":
                raise ValueError("interrupted")

        with (
            patch.object(worker.adds_fast, "install", return_value=tracker) as install,
            patch.object(
                queue, "training_prefix", return_value=nullcontext(receiver)
            ) as scope,
            patch.object(queue, "usage", side_effect=expected["resources"]),
            self.assertRaises(ValueError) if fault else nullcontext(),
        ):
            worker.run(path, SimpleNamespace(main=pilot), metrics)
        scope.assert_called_once_with(rank, count=200)
        receiver.attach.assert_called_once_with(trainer)
        self.assertEqual((callbacks.role, callbacks.validate), original)
        self.assertIs(metrics.UpdateMetrics, Metrics)
        tracker.remove.assert_called()
        if fault:
            self.assertFalse(dest.exists())
        else:
            tracker.close.assert_called_once_with()
            self.assertEqual(json.loads(dest.read_bytes()), example(rank, mode))
            self.assertEqual(
                json.loads((directory / "receiver.json").read_bytes()), expected
            )

    def test_both_arms(self):
        self.exercise(15, "fused")
        self.exercise(0, "original")

    def test_failed_run(self):
        for rank, fault in enumerate(("world", "skip", "train", "close"), 8):
            with self.subTest(fault=fault):
                self.exercise(rank, "fused", fault)
