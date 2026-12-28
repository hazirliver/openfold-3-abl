"""Check both rank routes and all 200 trial receipts without torch or a GPU."""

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
from scripts.openbind.profiling import tpf_slot_pair_rank as worker
from scripts.openbind.profiling.test_queue_thread import record

GIB = 2**30


def proof(n):
    return dict(
        version=1,
        crop=768,
        slots=60,
        first_block=18,
        recycles=n,
        no_grad=60 * n,
        forward=60,
        restored=60,
        copy_count=180,
        native=60 * (n + 1),
        released=60,
        retained_bytes=60 * 297 * 2**20,
        early_stops=30,
        memory_samples=3,
        alloc_retries=0,
        ooms=0,
        total_bytes=79 * GIB,
        min_free_bytes=10 * GIB,
        peak_allocated_bytes=60 * GIB,
        peak_reserved_bytes=63 * GIB,
    )


def example(rank, recycles=None):
    return [
        dict(rank=rank, step=step, proof=proof(n))
        for step, n in enumerate(
            [0, 1, 2, 3] * 50 if recycles is None else recycles, 201
        )
    ]


class Snapshot(unittest.TestCase):
    def setUp(self):
        # The private launcher generates this suffix from the 32-slot observer.
        self.enterContext(patch.object(worker.timing, "LIMIT", 60))
        self.enterContext(patch.object(worker.timing.slots, "LIMIT", 60))
        self.enterContext(patch.object(worker.timing.slots, "FIRST", 18))


class Receipts(Snapshot):
    def test_total_and_extrema(self):
        rows = example(7)
        rows[23]["proof"].update(min_free_bytes=9 * GIB, peak_allocated_bytes=62 * GIB)
        rows[-1]["proof"]["peak_reserved_bytes"] = 65 * GIB
        self.assertEqual(
            worker.validate(rows, 7),
            dict(
                updates=200,
                recycles=300,
                no_grad=18000,
                forward=12000,
                restored=12000,
                copy_count=36000,
                native=30000,
                released=12000,
                retained_bytes=60 * 297 * 2**20,
                early_stops=6000,
                memory_samples=600,
                alloc_retries=0,
                ooms=0,
                min_free_bytes=9 * GIB,
                peak_allocated_bytes=62 * GIB,
                peak_reserved_bytes=65 * GIB,
            ),
        )

    def test_wrong_rank_schedule_or_memory(self):
        rows = example(1)
        for rank in (False, True, 0, 8):
            with self.assertRaises(ValueError):
                worker.validate(rows, rank)
        for bad in (rows[1:], rows[::-1], rows * 2):
            with self.assertRaises(ValueError):
                worker.validate(bad, 1)
        for diff in (
            dict(step=201.0),
            dict(rank=True),
            dict(extra=0),
            dict(proof=proof(0) | {"restored": 59}),
            dict(proof=proof(0) | {"copy_count": 179}),
            dict(proof=proof(0) | {"total_bytes": 80 * GIB}),
            dict(proof=proof(0) | {"min_free_bytes": 8 * GIB - 1}),
            dict(proof=proof(0) | {"alloc_retries": 1}),
        ):
            with self.assertRaises(ValueError):
                worker.validate([rows[0] | diff, *rows[1:]], 1)


class Role(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base = root / "candidate"
        tools = self.tools = base / "src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        pair = self.pair = SimpleNamespace(
            KEYS=("candidate-slot-original", "candidate-slot-restore"),
            validate_plan=Mock(),
            __file__=str(tools / "tpf_slot_pair.py"),
        )
        Path(pair.__file__).write_text("# reader")
        self.enterContext(patch.object(profiling, "tpf_slot_pair", pair, create=True))
        for module in (worker, worker.timing, worker.timing.slots):
            source = Path(module.__file__)
            target = tools / source.name
            shutil.copyfile(source, target)
            self.enterContext(patch.object(module, "__file__", str(target)))
        self.plan = dict(
            case="tpf-slot-pair",
            slot_files={p.name: rerun.sha(p) for p in tools.iterdir()},
            slot_rank_sha256=rerun.sha(Path(worker.__file__)),
            receiver_sha256=rerun.RECEIVER_SHA256,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
        )
        (root / "plan.json").write_text(json.dumps(self.plan))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        os.environ.update(
            PAIR_ROOT=str(root),
            C=str(base),
            MODE="off",
            ARM="turbo",
            STOP="400",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="8",
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            SLURM_PROCID="3",
            SLURM_LOCALID="3",
            RUNTIME="8399",
            PARENT="parent-cueq-384-8051",
            TORCHINDUCTOR_COMPILE_THREADS="2",
        )
        (base / "plan").mkdir()
        self.arms = []
        for job, key in enumerate(pair.KEYS, 9801):
            folder = base / f"turbo-768-off.{job}"
            folder.mkdir()
            run = base / "runs" / f"compare-turbo-768-{job}"
            run.mkdir(parents=True)
            (folder / "run").write_text(str(run))
            (base / "plan" / key).write_text(str(folder) + "\n")
            env = dict(
                RUN_KEY=key,
                SLURM_JOB_ID=str(job),
                ATTEMPT=str(folder),
                OF3_OBSERVE=str(root / "observations" / key),
            )
            self.arms.append((env, folder, run / "runner.yaml"))

    def test_modes_and_clean_environment(self):
        for mode, (env, folder, path) in zip(worker.MODES, self.arms, strict=True):
            os.environ.update(env)
            self.assertEqual(worker.role(path), (folder, 3, mode))
            self.pair.validate_plan.assert_called_with(self.plan)
            for fault in (
                dict(MODE="markers"),
                dict(STOP="244"),
                dict(OF3_REPLAY="1"),
                dict(OF3_OUTER_ONLY="1"),
                dict(OF3_TPF_JOINT="1"),
                dict(SLURM_LOCALID="0"),
                dict(SLURM_JOB_ID="9800"),
                dict(RUN_KEY="candidate-head-direct"),
            ):
                with patch.dict(os.environ, fault), self.assertRaises(ValueError):
                    worker.role(path)
        with self.assertRaises(ValueError):
            worker.role(self.arms[0][2])

    def test_changed_helpers(self):
        env, _, path = self.arms[1]
        os.environ.update(env)
        for file in self.tools.iterdir():
            raw = file.read_bytes()
            file.write_text("changed")
            with self.assertRaises(ValueError):
                worker.role(path)
            file.write_bytes(raw)
        with (
            patch.object(self.pair, "__file__", str(self.tools / "other.py")),
            self.assertRaises(ValueError),
        ):
            worker.role(path)


class Pilot(Snapshot):
    def exercise(self, mode, fault=None):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "runner.yaml"
        dest = folder / "rank-3/slot-counts.json"
        trainer = SimpleNamespace(
            global_rank=3, local_rank=3, world_size=8, global_step=200
        )
        module = SimpleNamespace(model=object())
        expected = record(3, 200)
        receiver = Mock()
        receiver.receipt.return_value = expected["deliveries"]
        events = []

        class Metrics:
            observer = object()
            warmup = 20

            def on_fit_start(self, *args):
                pass

            def on_train_start(self, *args):
                self.step = trainer.global_step

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                self.microbatches = [batch]

            def on_train_batch_end(self, *args):
                self.step = trainer.global_step
                self.microbatches.clear()
                events.append(("boundary", self.step))

            def on_exception(self, *args):
                pass

        metrics = SimpleNamespace(UpdateMetrics=Metrics)

        def finish(step):
            events.append(("finish", step))
            return proof((step - 201) % 4)

        tracker = SimpleNamespace(
            start_step=lambda step: events.append(("start", step)),
            finish_step=finish,
            remove=Mock(),
        )

        def pilot(arg):
            self.assertEqual(arg, path)
            callback = metrics.UpdateMetrics()
            callback.on_fit_start(trainer, module)
            callback.on_train_start(trainer, module)
            for i in range(200):
                draw = dict(batch_idx=i, tokens=768, recycles=i % 4)
                callback.on_train_batch_start(trainer, module, draw, i)
                if i == 0 and fault:
                    if fault in ("abort", "exception"):
                        if fault == "exception":
                            callback.on_exception(trainer, module, RuntimeError())
                        raise ValueError("aborted")
                    draw.update(fault)
                trainer.global_step += 1
                callback.on_train_batch_end(trainer, module, None, draw, i)
            self.assertFalse(dest.exists())

        with (
            patch.object(worker, "role", return_value=(folder, 3, mode)),
            patch.object(worker.timing, "install", return_value=tracker) as install,
            patch.object(
                queue_thread, "training_prefix", return_value=nullcontext(receiver)
            ) as prefix,
            patch.object(queue_thread, "usage", side_effect=expected["resources"]),
            self.assertRaises(ValueError) if fault else nullcontext(),
        ):
            worker.run(path, SimpleNamespace(main=pilot), metrics)
        self.assertIs(metrics.UpdateMetrics, Metrics)
        prefix.assert_called_once_with(3, count=200)
        receiver.attach.assert_called_once_with(trainer)
        if mode == "restore":
            install.assert_called_once_with(module.model, crop=768)
            tracker.remove.assert_called_once_with()
        else:
            install.assert_not_called()
            tracker.remove.assert_not_called()
        if fault or mode == "original":
            self.assertFalse(dest.exists())
        else:
            self.assertEqual(json.loads(dest.read_bytes()), example(3))
        if not fault:
            sequence = (
                ("start", "finish", "boundary") if mode == "restore" else ("boundary",)
            )
            self.assertEqual(
                events, [(e, i) for i in range(201, 401) for e in sequence]
            )
            self.assertEqual(
                json.loads(dest.with_name("receiver.json").read_bytes()), expected
            )

    def test_receiver_in_both_arms(self):
        for mode in worker.MODES:
            self.exercise(mode)

    def test_bad_draw_and_exception_cleanup(self):
        for fault in (
            "abort",
            "exception",
            dict(recycles=1),
            dict(recycles=False),
            dict(tokens=384),
            dict(batch_idx=1),
        ):
            with self.subTest(fault=fault):
                self.exercise("restore", fault)
