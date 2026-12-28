"""CPU-only rank, receiver and scratch binding checks for joint timing."""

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
from scripts.openbind.profiling import stack_joint_pair_rank as worker
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_tpf_joint_build import example as build
from scripts.openbind.profiling.test_tpf_joint_timing import example as proof


def example(rank, mode, recycles=None):
    return [
        dict(rank=rank, step=step, proof=proof(r, joint=mode == "tiles"))
        for step, r in enumerate([1] * 200 if recycles is None else recycles, 201)
    ]


class Receipts(unittest.TestCase):
    def test_totals(self):
        for mode in worker.MODES:
            for rank in range(8):
                rows = example(rank, mode, list(range(4)) * 50)
                self.assertEqual(
                    worker.validate(rows, rank, mode),
                    dict(
                        updates=200,
                        recycles=300,
                        forward=72800,
                        backward=20800,
                        stock16_forward=11200,
                        stock16_backward=3200,
                        joint_forward=72800 if mode == "tiles" else 0,
                        joint_backward=20800 if mode == "tiles" else 0,
                    ),
                )

    def test_rejection(self):
        rows = example(1, "tiles")
        for rank, mode in (
            (True, "tiles"),
            (0, "tiles"),
            (1, "original"),
            (1, "other"),
        ):
            with self.assertRaises(ValueError):
                worker.validate(rows, rank, mode)
        for invalid in (None, rows[1:], rows[::-1], rows + rows):
            with self.assertRaises(ValueError):
                worker.validate(invalid, 1, "tiles")
        for changes in (
            dict(rank=True),
            dict(step=201.0),
            dict(extra=0),
            dict(proof=proof(joint=False)),
            dict(proof=proof() | {"recycles": 2}),
            dict(proof=proof() | {"stock16_forward": 0}),
        ):
            with self.assertRaises(ValueError):
                worker.validate([rows[0] | changes, *rows[1:]], 1, "tiles")


class Role(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base = root / "candidate"
        tools = base / "src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        source = Path(worker.__file__)
        timing = Path(worker.timing.__file__)
        for f in (source, timing, *rerun.tpf_joint_files(source.parent)):
            shutil.copyfile(f, tools / f.name)
        self.enterContext(patch.object(worker, "__file__", str(tools / source.name)))
        self.plan = dict(
            case="stack-joint-pair",
            joint_rank_sha256=rerun.sha(source),
            joint_timing_sha256=rerun.sha(timing),
            receiver_sha256=rerun.RECEIVER_SHA256,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
            tpf_joint_sha256=rerun.TPF_JOINT_BUNDLE,
            tpf_joint_text=rerun.TPF_JOINT_TEXT,
        )
        (root / "plan.json").write_text(json.dumps(self.plan))
        self.pair = SimpleNamespace(
            KEYS=("candidate-joint-original", "candidate-joint-tiles"),
            validate_plan=Mock(),
        )
        self.enterContext(
            patch.object(profiling, "stack_joint_pair", self.pair, create=True)
        )
        self.receipt = build(pinned=True) | dict(
            text_sha256=rerun.TPF_JOINT_TEXT, replica_sha256=rerun.TPF_JOINT_TEXT
        )
        self.scratch = root / "scratch"
        self.scratch.mkdir(mode=0o700)
        (self.scratch / "build.json").write_text(json.dumps(dict(receipt=self.receipt)))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        os.environ.update(
            PAIR_ROOT=str(root),
            C=str(base),
            MODE="off",
            STOP="400",
            ARM="turbo",
            OF3_TPF_JOINT=str(self.scratch),
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="8",
            OF3_TRAIN_SEED="42",
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            SLURM_PROCID="7",
            SLURM_LOCALID="7",
            RUNTIME="8399",
            PARENT="parent-cueq-384-8051",
            TORCHINDUCTOR_COMPILE_THREADS="2",
        )
        (base / "plan").mkdir()
        self.paths = {}
        for key, job in zip(self.pair.KEYS, ("9001", "9002"), strict=True):
            attempt = base / f"turbo-768-off.{job}"
            attempt.mkdir()
            run = base / "runs" / f"compare-turbo-768-{job}"
            run.mkdir(parents=True)
            (attempt / "run").write_text(str(run))
            (attempt / "joint-build.json").write_text(json.dumps(self.receipt))
            (base / "plan" / key).write_text(str(attempt) + "\n")
            self.paths[key] = (
                dict(
                    RUN_KEY=key,
                    SLURM_JOB_ID=job,
                    ATTEMPT=str(attempt),
                    OF3_OBSERVE=str(root / "observations" / key),
                ),
                attempt,
                run / "runner.yaml",
            )

    def test_roles(self):
        for key, (env, folder, path) in self.paths.items():
            os.environ.update(env)
            self.assertEqual(
                worker.role(path), (folder, 7, key.removeprefix("candidate-joint-"))
            )
            self.pair.validate_plan.assert_called_with(self.plan)
            other = next(v for k, (v, _, _) in self.paths.items() if k != key)
            for change in (
                dict(RUN_KEY=other["RUN_KEY"], OF3_OBSERVE=other["OF3_OBSERVE"]),
                dict(SLURM_JOB_ID=other["SLURM_JOB_ID"]),
                dict(STOP="205"),
                dict(MODE="markers"),
                dict(OF3_REPLAY="1"),
                dict(OF3_OUTER_ONLY="1"),
                dict(OF3_NODES="2"),
                dict(SLURM_LOCALID="0"),
                dict(OF3_TPF_JOINT=""),
            ):
                with patch.dict(os.environ, change), self.assertRaises(ValueError):
                    worker.role(path)

    def test_build_and_source_identity(self):
        env, folder, path = self.paths[self.pair.KEYS[1]]
        os.environ.update(env)
        tools = Path(worker.__file__).parent
        for p in (tools / "tpf_joint_timing.py", tools / "tpf_joint_route.py"):
            data = p.read_bytes()
            p.write_text("changed")
            with self.assertRaises(ValueError):
                worker.role(path)
            p.write_bytes(data)
        target = folder / "joint-build.json"
        target.write_text(json.dumps(self.receipt | dict(pinned=0)))
        with self.assertRaises(ValueError):
            worker.role(path)
        target.write_text(json.dumps(self.receipt))
        (self.scratch / "build.json").write_text('{"receipt":{}}')
        with self.assertRaises(ValueError):
            worker.role(path)


class Pilot(unittest.TestCase):
    def exercise(self, mode, fault=None):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "runner.yaml"
        dest = folder / "rank-3/joint-counts.json"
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

            def on_train_batch_start(self, trainer, module, draw, i):
                self.microbatches = [draw]

            def on_train_batch_end(self, *args):
                self.microbatches = []
                self.step = trainer.global_step

            def on_exception(self, *args):
                pass

        metrics = SimpleNamespace(UpdateMetrics=Metrics)

        def install(model, crop, *, joint):
            self.assertEqual((model, crop, joint), (module.model, 768, mode == "tiles"))
            i = trainer.global_step - 200
            events.append("install")

            def close():
                events.append("close")
                return proof(i % 4, joint=joint)

            return SimpleNamespace(close=close, remove=lambda: events.append("abort"))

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
            patch.object(worker.timing, "install", install),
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
        if fault:
            self.assertEqual(
                events, ["install", "abort" if isinstance(fault, str) else "close"]
            )
            self.assertFalse(dest.exists())
        else:
            self.assertEqual(events, ["install", "close"] * 200)
            self.assertEqual(
                json.loads(dest.read_bytes()), example(3, mode, list(range(4)) * 50)
            )
            self.assertEqual(
                json.loads(dest.with_name("receiver.json").read_bytes()), expected
            )

    def test_both(self):
        for mode in worker.MODES:
            self.exercise(mode)

    def test_wrong_draw_or_abort(self):
        for fault in (
            "abort",
            "exception",
            dict(recycles=1),
            dict(recycles=False),
            dict(tokens=384),
            dict(batch_idx=1),
        ):
            with self.subTest(fault=fault):
                self.exercise("tiles", fault)
