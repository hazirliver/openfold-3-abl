"""Check both launch paths with a simulated Lightning callback and loader."""

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.openbind.profiling import receive_rank


class Metrics:
    def on_fit_start(self, trainer, pl_module):
        self.started = True

    def on_train_start(self, trainer, pl_module):
        self.warmup = 20
        self.observer = self.started

    def on_train_batch_end(self, trainer, *args):
        self.step = trainer.global_step


class CleanReceiver(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "rank-3"
        self.trainer = SimpleNamespace(
            global_step=200, global_rank=3, local_rank=3, world_size=8
        )
        self.metrics = SimpleNamespace(UpdateMetrics=Metrics)
        self.pilot = SimpleNamespace(main=self.fit)
        self.handle = Mock()
        self.handle.receipt.return_value = {"batches": 200}
        self.queue = Mock()
        self.queue.usage.side_effect = lambda n: {"step": n}
        self.queue.training_prefix.side_effect = self.scope
        self.closed = False
        self.steps = range(201, 401)

    @contextmanager
    def scope(self, rank, count):
        self.assertEqual((rank, count), (3, 200))
        try:
            yield self.handle
        finally:
            self.closed = True

    def fit(self, path):
        self.assertEqual(path, Path("runner.yaml"))
        callback = self.metrics.UpdateMetrics()
        callback.on_fit_start(self.trainer, None)
        callback.on_train_start(self.trainer, None)
        for i in self.steps:
            self.trainer.global_step = i
            callback.on_train_batch_end(self.trainer, None, None, None, i - 201)

    def execute(self, key):
        receive_rank.run(
            Path("runner.yaml"), 3, key, self.out, self.metrics, self.pilot, self.queue
        )

    def read(self, name):
        return json.loads((self.out / name).read_bytes())

    def test_control(self):
        self.execute("candidate-sync")
        self.queue.training_prefix.assert_not_called()
        self.assertFalse((self.out / "receiver.json").exists())
        self.assertEqual(
            self.read("resource-check.json"), [{"step": i} for i in (201, 220, 400)]
        )
        self.assertIs(self.metrics.UpdateMetrics, Metrics)

    def test_receive(self):
        self.execute("candidate-receive")
        self.handle.attach.assert_called_once_with(self.trainer)
        data = self.read("receiver.json")
        self.assertEqual(data["resources"], self.read("resource-check.json"))
        self.queue.check_record.assert_called_once_with(data, 3, count=200)
        self.assertEqual(data["deliveries"]["batches"], 200)
        self.assertIs(self.metrics.UpdateMetrics, Metrics)
        self.assertTrue(self.closed)

    def test_interruption_restores_metrics_and_closes_loader(self):
        self.steps = range(201, 400)
        with self.assertRaises(ValueError):
            self.execute("candidate-receive")
        self.assertTrue(self.closed)
        self.assertIs(self.metrics.UpdateMetrics, Metrics)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_wrong_rank(self):
        self.trainer.local_rank = 7
        with self.assertRaises(ValueError):
            self.execute("candidate-receive")
        self.assertTrue(self.closed)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_wrong_role(self):
        with self.assertRaises(ValueError):
            self.execute("candidate-placement")
        self.assertFalse(self.out.exists())
