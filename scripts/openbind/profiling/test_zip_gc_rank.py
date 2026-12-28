"""Exercise both passive ZIP diagnostics with synthetic trainer callbacks."""

import gc
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import openbind
from scripts.openbind.profiling import queue_thread, rerun, zip_gc_rank, zip_receive


class Metrics:
    def on_fit_start(self, *args):
        pass

    def on_train_start(self, trainer, module):
        self.step, self.warmup = trainer.global_step, 20
        self.device, self.cuda = module.device, True
        self.observer = object()

    def on_train_epoch_start(self, trainer, module):
        self.previous = perf_counter()

    def on_train_batch_start(self, *args):
        pass

    def on_train_batch_end(self, trainer, *args):
        self.step, self.previous = trainer.global_step, perf_counter()

    def on_exception(self, trainer, module, error):
        self.error = error


class Passive(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.attempt = self.root / "candidate/trial"
        self.attempt.mkdir(parents=True)
        self.out = self.attempt / "rank-3"
        self.trainer = SimpleNamespace(
            current_epoch=1, global_step=200, global_rank=3, local_rank=3, world_size=8
        )
        self.sync = Mock(return_value=object())
        self.manager = SimpleNamespace(_sync_and_average_grads=self.sync)
        self.module = SimpleNamespace(
            device=SimpleNamespace(index=3), grad_manager=self.manager
        )
        self.metrics = SimpleNamespace(UpdateMetrics=Metrics)
        self.pilot = SimpleNamespace(main=self.fit)
        self.receiver = Mock()
        self.receiver.receipt.return_value = {"count": 200}
        self.queue = Mock()
        self.queue.usage.side_effect = lambda step: dict(step=step)
        self.queue.training_prefix.return_value = nullcontext(self.receiver)
        self.callbacks = list(gc.callbacks)
        self.policy = gc.isenabled(), gc.get_threshold()
        self.issue = None

    def tearDown(self):
        self.assertEqual(gc.callbacks, self.callbacks)
        self.assertEqual(self.policy, (gc.isenabled(), gc.get_threshold()))
        self.assertIs(self.metrics.UpdateMetrics, Metrics)
        self.assertIs(self.manager._sync_and_average_grads, self.sync)

    def fit(self, path):
        self.assertEqual(path, Path("runner.yaml"))
        t, module = self.trainer, self.module
        c = self.callback = self.metrics.UpdateMetrics()
        c.on_fit_start(t, module)
        c.on_train_start(t, module)
        c.on_train_epoch_start(t, module)
        self.stamps = [round(c.previous * 1e9)]
        for i in range(200):
            c.on_train_batch_start(t, module, {}, i)
            if i == 2:
                gc.collect(0)
                if self.issue in ("abort", "callback"):
                    error = RuntimeError("interrupted")
                    if self.issue == "callback":
                        c.on_exception(t, module, error)
                        self.assertEqual(gc.callbacks, self.callbacks)
                        self.assertIs(self.manager._sync_and_average_grads, self.sync)
                    raise error
                if self.issue == "duplicate":
                    self.manager._sync_and_average_grads()
            if i != 2 or self.issue != "missing":
                self.assertIs(
                    self.manager._sync_and_average_grads(), self.sync.return_value
                )
            t.global_step += 1
            c.on_train_batch_end(t, module, None, {}, i)
            self.stamps.append(round(c.previous * 1e9))
        self.assertEqual(gc.callbacks, self.callbacks)
        self.assertFalse(any(self.out.iterdir()))
        if self.issue == "late":
            raise RuntimeError("late pilot error")

    def execute(self, key="candidate-sync"):
        zip_gc_rank.run(
            Path("runner.yaml"), 3, key, self.out, self.metrics, self.pilot, self.queue
        )

    def receipt(self):
        data = json.loads((self.out / "trainer-gc.json").read_bytes())
        self.assertIs(zip_gc_rank.validate(data, 3), data)
        self.assertEqual([data["start"], *data["gc"]["boundaries"]], self.stamps)
        self.assertEqual(self.sync.call_count, 200)
        self.assertTrue(any(r["step"] == 203 for r in data["gc"]["events"]))
        self.assertEqual((data["enabled"], tuple(data["thresholds"])), self.policy)
        return data

    def test_synchronous(self):
        self.execute()
        self.queue.training_prefix.assert_not_called()
        self.assertFalse(self.receipt()["changed"])
        self.assertEqual(
            {p.name for p in self.out.iterdir()},
            {"trainer-gc.json", "resource-check.json"},
        )

    def test_receiver_and_transient_change(self):
        with patch.object(zip_gc_rank, "gc", wraps=gc) as policy:
            enabled, thresholds = self.policy
            policy.isenabled.side_effect = [enabled, not enabled] + [enabled] * 400
            policy.get_threshold.return_value = thresholds
            self.execute("candidate-receive")
        self.receiver.attach.assert_called_once_with(self.trainer)
        self.assertTrue(self.receipt()["changed"])
        self.assertTrue((self.out / "receiver.json").is_file())
        self.assertTrue((self.out / "resource-check.json").is_file())

    def test_interrupted(self):
        for issue in ("abort", "callback", "late", "duplicate", "missing"):
            self.issue = issue
            self.out = self.attempt / issue / "rank-3"
            self.out.parent.mkdir()
            self.trainer.global_step = 200
            with (
                self.subTest(issue=issue),
                self.assertRaises(
                    ValueError if issue in ("duplicate", "missing") else RuntimeError
                ),
            ):
                self.execute()
            self.assertFalse(any(self.out.iterdir()))
            self.assertEqual(gc.callbacks, self.callbacks)
            self.assertIs(self.manager._sync_and_average_grads, self.sync)

    def test_wrong_device(self):
        self.module.device.index = 0
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(any(self.out.iterdir()))

    def test_reject_corruption(self):
        self.execute()
        data = self.receipt()
        for change in (
            lambda d: d.update(rank=4),
            lambda d: d.update(start=d["steps"][0]["sync_in"]),
            lambda d: d.update(changed=1),
            lambda d: d.update(enabled=0),
            lambda d: d.update(thresholds=[0, 0, -1]),
            lambda d: d.update(private="unexpected"),
            lambda d: d["steps"].pop(),
            lambda d: d["steps"].reverse(),
            lambda d: d["steps"][0].update(sync_in=True),
            lambda d: d["steps"][1].update(sync_in=d["steps"][0]["sync_out"]),
            lambda d: d["steps"][2].update(sync_out=d["steps"][2]["sync_in"]),
            lambda d: d["steps"][3].update(end=d["steps"][3]["end"] + 1),
            lambda d: d["gc"]["events"][0].update(rank=5),
            lambda d: d["gc"]["events"][0].update(step=999),
            lambda d: d["gc"]["events"][0].update(cpu=-1),
            lambda d: d["gc"].update(count=0),
        ):
            bad = deepcopy(data)
            change(bad)
            with self.assertRaises(ValueError):
                zip_gc_rank.validate(bad, 3)

    def test_entry(self):
        env = dict(
            PAIR_ROOT=str(self.root),
            C=str(self.attempt.parent),
            ATTEMPT=str(self.attempt),
            RUN_KEY="clean-1",
            SLURM_PROCID="3",
            SLURM_LOCALID="3",
            SLURM_JOB_NUM_NODES="1",
            SLURM_NTASKS="8",
            MODE="off",
            STOP="400",
            OF3_SHARED_GRAPH_LOOP="1",
            OF3_TRIANGLE_BACKEND="cueq",
            OF3_OBSERVE=str(self.root / "observations/candidate-clean-1"),
        )
        script = Path(zip_gc_rank.__file__)
        digest = rerun.sha(script)
        queue_digest = rerun.sha(Path(queue_thread.__file__))
        plan = dict(
            jobs=zip_receive.JOBS,
            gc_rank_sha256=digest,
            trainer_gc_sha256=rerun.TRAINER_GC_SHA256,
            receiver_sha256=queue_digest,
        )
        (self.root / "plan.json").write_text(json.dumps(plan))
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", [str(script), "runner.yaml"]),
            patch.object(openbind, "metrics", self.metrics, create=True),
            patch.object(openbind, "pilot_rank", self.pilot, create=True),
            patch.object(zip_receive, "validate_plan") as check,
            patch.multiple(
                rerun, ZIP_GC_RANK_SHA256=digest, ZIP_RECEIVER_SHA256=queue_digest
            ),
            patch.object(queue_thread, "usage", self.queue.usage),
        ):
            for change in (
                dict(SLURM_LOCALID="2"),
                dict(SLURM_NTASKS="16"),
                dict(MODE="markers"),
            ):
                with patch.dict(os.environ, change), self.assertRaises(ValueError):
                    runpy.run_path(str(script), run_name="__main__")
            for source in (
                "ZIP_GC_RANK_SHA256",
                "TRAINER_GC_SHA256",
                "ZIP_RECEIVE_RANK_SHA256",
            ):
                with (
                    patch.object(rerun, source, "0" * 64),
                    self.assertRaises(ValueError),
                ):
                    runpy.run_path(str(script), run_name="__main__")
            check.reset_mock()
            runpy.run_path(str(script), run_name="__main__")
            check.assert_called_once_with(plan)
        self.receipt()
