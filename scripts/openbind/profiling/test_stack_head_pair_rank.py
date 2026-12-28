"""Anonymous 200-update replay receipts and CPU-only head timing tests."""

import json
import os
import shutil
import unittest
import weakref
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import queue_thread, rerun
from scripts.openbind.profiling import stack_head_pair_rank as worker
from scripts.openbind.profiling.test_queue_thread import record


def proof(mode, recycles=1):
    passes = recycles + 2
    original = 104 * passes if mode == "original" else 0
    direct = 104 * passes if mode == "direct" else 0
    return dict(
        recycles=recycles,
        no_grad=104 * recycles,
        forward=104,
        recompute=104,
        msa=8 * passes,
        trunk=96 * passes,
        original=original,
        direct=direct,
        confidence_fp32=16,
        swapped=3 * original,
        head_major=3 * direct,
        dense_upstream=312,
    )


def example(rank, mode, recycles=None):
    return [
        dict(rank=rank, step=step, proof=proof(mode, r))
        for step, r in enumerate([1] * 200 if recycles is None else recycles, 201)
    ]


class Receipts(unittest.TestCase):
    def test_both(self):
        for mode in ("original", "direct"):
            for rank in range(8):
                rows = example(rank, mode, list(range(4)) * 50)
                result = worker.validate(rows, rank, mode)
                self.assertEqual(result["updates"], 200)
                self.assertEqual(result["recycles"], 300)
                self.assertEqual(result[mode], 104 * 700)
                self.assertEqual(result["dense_upstream"], 312 * 200)
                self.assertEqual(result["confidence_fp32"], 3200)

    def test_rejection(self):
        rows = example(1, "original")
        for args in (
            (True, "original"),
            (0, "original"),
            (1, "direct"),
            (1, "control"),
        ):
            with self.assertRaises(ValueError):
                worker.validate(rows, *args)
        for invalid in (None, rows[:-1], rows[::-1], rows + rows):
            with self.assertRaises(ValueError):
                worker.validate(invalid, 1, "original")
        for change in (
            dict(step=201.0),
            dict(rank=True),
            dict(extra=1),
            dict(proof=proof("original", 4)),
            dict(proof=proof("direct")),
        ):
            with self.assertRaises(ValueError):
                worker.validate([rows[0] | change, *rows[1:]], 1, "original")
        for k, v in proof("original").items():
            for bad in (True, v + 1):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    worker.validate(
                        [dict(rows[0], proof=proof("original") | {k: bad}), *rows[1:]],
                        1,
                        "original",
                    )


class RoleTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base = root / "candidate"
        tools = base / "src/scripts/openbind/profiling"
        tools.mkdir(parents=True)
        source = Path(worker.__file__)
        for file in (source, *rerun.head_files(source.parent, True)):
            shutil.copyfile(file, tools / file.name)
        self.enterContext(patch.object(worker, "__file__", str(tools / source.name)))
        self.plan = dict(
            head_rank_sha256=rerun.sha(source),
            receiver_sha256=rerun.RECEIVER_SHA256,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
        )
        (root / "plan.json").write_text(json.dumps(self.plan))
        self.pair = SimpleNamespace(
            KEYS=("candidate-head-original", "candidate-head-direct"),
            validate_plan=Mock(),
        )
        self.enterContext(
            patch.object(profiling, "stack_head_pair", self.pair, create=True)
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
                worker.role(path), (folder, 7, key.removeprefix("candidate-head-"))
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
        env, _, path = self.paths["candidate-head-original"]
        os.environ.update(env)
        (Path(worker.__file__).parent / "verify_head_joint.py").write_text("changed")
        with self.assertRaises(ValueError):
            worker.role(path)


class Pilot(unittest.TestCase):
    def exercise(self, mode, fault=None):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "runner.yaml"
        dst = folder / "rank-3/head-counts.json"
        trainer = SimpleNamespace(
            global_rank=3, local_rank=3, world_size=8, global_step=200
        )
        module = SimpleNamespace(model=object())
        tracker = Mock()
        tracker.receipt.side_effect = lambda r: proof(mode, r)
        expected = record(3, 200)
        receiver = Mock()
        receiver.receipt.return_value = expected["deliveries"]

        class Metrics:
            observer = object()
            warmup = 20

            def on_fit_start(self, *args):
                pass

            def on_train_start(self, *args):
                self.step = trainer.global_step

            def on_train_batch_end(self, *args):
                self.microbatches = []
                self.step = trainer.global_step

        metrics = SimpleNamespace(UpdateMetrics=Metrics)

        def pilot(arg):
            self.assertEqual(arg, path)
            callback = metrics.UpdateMetrics()
            callback.on_fit_start(trainer, module)
            callback.on_train_start(trainer, module)
            install.assert_called_once_with(module.model, mode)
            for i in range(200):
                draw = dict(batch_idx=i, tokens=768, recycles=i % 4)
                if i == 199 and isinstance(fault, dict):
                    draw.update(fault)
                callback.microbatches = [draw]
                trainer.global_step += 1
                callback.on_train_batch_end(trainer, module, None, None, i)
            self.assertFalse(dst.exists())
            if fault == "abort":
                raise ValueError("aborted")

        with (
            patch.object(worker, "role", return_value=(folder, 3, mode)),
            patch.object(worker, "install", return_value=tracker) as install,
            patch.object(
                queue_thread, "training_prefix", return_value=nullcontext(receiver)
            ) as prefix,
            patch.object(queue_thread, "usage", side_effect=expected["resources"]),
            self.assertRaises(ValueError) if fault else nullcontext(),
        ):
            worker.run(path, SimpleNamespace(main=pilot), metrics)
        self.assertIs(metrics.UpdateMetrics, Metrics)
        tracker.remove.assert_called()
        prefix.assert_called_once_with(3, count=200)
        receiver.attach.assert_called_once_with(trainer)
        if fault:
            self.assertFalse(dst.exists())
            return
        tracker.close.assert_called_once_with()
        self.assertEqual(
            json.loads(dst.read_bytes()), example(3, mode, list(range(4)) * 50)
        )
        self.assertEqual(
            json.loads(dst.with_name("receiver.json").read_bytes()), expected
        )

    def test_both_receivers(self):
        for mode in worker.MODES:
            self.exercise(mode)

    def test_abort_or_wrong_draw(self):
        for fault in (
            "abort",
            dict(tokens=384),
            dict(recycles=4),
            dict(recycles=True),
            dict(batch_idx=0),
        ):
            with self.subTest(fault=fault):
                self.exercise("direct", fault)


@unittest.skipUnless(find_spec("torch"), "requires CPU PyTorch")
class TensorChecks(unittest.TestCase):
    def setUp(self):
        import torch

        from scripts.openbind.profiling import head_eligibility as guard

        self.torch = torch
        self.guard = guard
        self.n = 6
        self.enterContext(patch.object(guard, "eligible", return_value=True))
        self.enterContext(
            patch.object(
                guard,
                "_direct",
                lambda mha, x: tuple(t.contiguous() for t in mha.stock(x, x, False)),
            )
        )

    def layer(self):
        n = self.n

        class Mha:
            training = True

            def stock(self, x, kv, apply_scale):
                assert x is kv and not apply_scale
                return tuple(
                    (x * i).view(1, n, n, 4, 32).transpose(2, 3) for i in (1, 2, 3)
                )

            _prep_qkv = stock

        return Mha()

    def test_checkpoint_and_cleanup(self):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        for mode in worker.MODES:
            tracker = worker._Timing(mode, self.guard, torch.device("cpu"), self.n)
            self.addCleanup(tracker.remove)
            modules = [self.layer() for _ in worker.FAMILIES]
            for i, (family, mha) in enumerate(
                zip(worker.FAMILIES, modules, strict=True)
            ):
                tracker.bind(i, family, mha)

            def call(mha, x):
                return sum(
                    t.contiguous().square().sum() for t in mha._prep_qkv(x, x, False)
                )

            for cycles in (0, 3):
                for i, mha in enumerate(modules):
                    dtype = torch.bfloat16 if i < 104 else torch.float32
                    x = torch.ones(
                        1, self.n, self.n, 128, dtype=dtype, requires_grad=True
                    )
                    if i < 104:
                        with torch.no_grad():
                            for _ in range(cycles):
                                call(mha, x)
                    checkpoint(call, mha, x, use_reentrant=False).backward()
                    self.assertTrue(torch.all(x.grad == 28))
                ref = weakref.ref(x)
                del x
                self.assertIsNone(ref())
                with self.assertRaises(ValueError):
                    tracker.receipt((cycles + 1) % 4)
                self.assertEqual(tracker.receipt(cycles), proof(mode, cycles))
                self.assertFalse(tracker.handles)
            with self.assertRaises(ValueError):
                tracker.close()
            self.assertTrue(all("_prep_qkv" not in vars(mha) for mha in modules))

    def test_fallback_and_missing_gradient(self):
        torch = self.torch
        tracker = worker._Timing("direct", self.guard, torch.device("cpu"), self.n)
        self.addCleanup(tracker.remove)
        mha = self.layer()
        tracker.bind(0, "msa", mha)
        x = torch.ones(1, self.n, self.n, 128, dtype=torch.bfloat16)
        with (
            torch.no_grad(),
            patch.object(self.guard, "eligible", return_value=False),
            self.assertRaises(ValueError),
        ):
            mha._prep_qkv(x, x, False)
        with self.assertRaises(ValueError):
            tracker.receipt(0)
        x.requires_grad_()
        result = mha._prep_qkv(x, x, False)
        tracker.remove()
        sum(t.sum() for t in result).backward()
        self.assertTrue(torch.all(x.grad == 6))
