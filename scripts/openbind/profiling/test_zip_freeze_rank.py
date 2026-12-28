"""CPU-only staged callback and receipt tests with a private fake collector."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import zip_freeze_rank as probe

clean = probe.clean


def example(rank=0, freeze=False):
    rows = []
    gen2 = 4
    for step in clean.POINTS:
        n = clean.count(step, True)
        before = 1000 - (step - 220) if freeze and step > 220 else 0
        rows.append(
            dict(
                step=step,
                before=before,
                after=(before or 1000) if freeze and step != 400 else 0,
                transition_ns=100 if freeze and step in (220, 400) else 0,
                collect_ns=[1000] * n,
                collected=[0] * n,
                gen2_before=gen2,
                gen2_after=gen2 + n,
                rss_bytes=2**30,
                peak_allocated_bytes=24 * 2**30,
                peak_reserved_bytes=26 * 2**30,
            )
        )
        gen2 += n
    return dict(rank=rank, freeze=freeze, rows=rows)


class Receipts(unittest.TestCase):
    def test_reconcile(self):
        for rank in range(8):
            for freeze in (False, True):
                data = example(rank, freeze)
                data["rows"][-1]["collected"][0] = 35
                data["rows"][-1]["gen2_before"] += 2
                data["rows"][-1]["gen2_after"] += 2
                counts = probe.validate(data, rank, freeze)
                self.assertEqual(counts["counts"][-1][-2:], [35, 0])
                self.assertEqual(
                    clean.validate(counts, rank, True),
                    dict(explicit=16, total=18, residual=0),
                )

    def test_reject(self):
        for edit in (dict(freeze=1), dict(rank=False), dict(rows=[]), dict(extra=0)):
            with self.assertRaises(ValueError):
                probe.validate(example(0, True) | edit, 0, True)
        for index, change in (
            (0, dict(before=1)),
            (0, dict(after=0)),
            (0, dict(transition_ns=0)),
            (1, dict(before=1001)),
            (1, dict(before=0)),
            (1, dict(after=999)),
            (1, dict(step=233)),
            (1, dict(transition_ns=100)),
            (1, dict(gen2_before=3)),
            (1, dict(gen2_after=5)),
            (1, dict(rss_bytes=0)),
            (1, dict(unknown=0)),
            (1, dict(peak_allocated_bytes=27 * 2**30)),
            (1, dict(peak_reserved_bytes=25 * 2**30)),
            (1, dict(collected=[True])),
            (1, dict(collect_ns=[0])),
            (-1, dict(collect_ns=[1])),
            (-1, dict(collected=[1, 1])),
            (-1, dict(after=1)),
            (-1, dict(transition_ns=0)),
        ):
            data = example(0, True)
            data["rows"][index].update(change)
            with (
                self.subTest(index=index, keys=list(change)),
                self.assertRaises(ValueError),
            ):
                probe.validate(data, 0, True)
        data = example()
        data["rows"][0]["after"] = 1
        with self.assertRaises(ValueError):
            probe.validate(data, 0, False)

    def test_host_only_memory(self):
        cuda = SimpleNamespace(
            max_memory_allocated=lambda d: 9 if d == "mock" else 0,
            max_memory_reserved=lambda d: 11 if d == "mock" else 0,
        )
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)):
            result = probe._memory("mock")
        self.assertGreater(result["rss_bytes"], 0)
        self.assertEqual(result["peak_allocated_bytes"], 9)
        self.assertEqual(result["peak_reserved_bytes"], 11)


class Collector:
    def __init__(self, trainer, events, fail):
        self.trainer, self.events, self.fail = trainer, events, fail
        self.frozen, self.collections = 0, 4
        self.enabled, self.thresholds, self.garbage = True, clean.THRESHOLDS, []

    def isenabled(self):
        return self.enabled

    def get_threshold(self):
        return self.thresholds

    def get_stats(self):
        return [{}, {}, dict(collections=self.collections)]

    def get_freeze_count(self):
        return self.frozen

    def freeze(self):
        assert self.frozen == 0
        self.events.append(("freeze", self.trainer.global_step))
        self.frozen = 1000
        if self.fail == "freeze":
            raise RuntimeError("freeze")

    def unfreeze(self):
        assert self.frozen
        self.events.append(("unfreeze", self.trainer.global_step))
        if self.fail == "unfreeze":
            self.fail = None
            raise RuntimeError("unfreeze")
        self.frozen = 0

    def collect(self, generation):
        assert generation == 2
        step = self.trainer.global_step
        self.events.append(("collect", step))
        self.collections += 1
        if self.frozen:
            self.frozen -= 1
        if self.fail == "collect" and step == 244:
            raise RuntimeError("collect")
        if self.fail == "thresholds" and step == 232:
            self.thresholds = (700, 10, 10)
        if self.fail == "garbage" and step == 400:
            self.garbage.append("garbage")
        if self.fail == "disabled" and step == 244:
            self.enabled = False
        return 0


class Callback(unittest.TestCase):
    def run_case(self, freeze, fail=None):
        events = []
        trainer = SimpleNamespace(global_step=200)
        gc = Collector(trainer, events, fail)
        self.collector = gc
        if fail == "foreign":
            gc.frozen = 10

        class Base:
            step = 200
            device = "device"

            def on_train_batch_end(self, trainer, *args):
                self.step = trainer.global_step
                events.append(("end", self.step))
                if fail == "trainer" and self.step == 221:
                    raise RuntimeError("trainer")

        def run(path, rank, key, directory, metrics, pilot, queue):
            self.assertEqual(
                (rank, key, queue), (3, "candidate-receive", clean.queue_thread)
            )
            obj = metrics.UpdateMetrics()
            for i in range(200):
                trainer.global_step += 1
                if fail == "incomplete" and i == 192:
                    break
                obj.on_train_batch_end(trainer, None, None, None, i)

        def memory(device):
            self.assertEqual(device, "device")
            events.append(("sample", trainer.global_step))
            return dict(
                rss_bytes=2**30, peak_allocated_bytes=8192, peak_reserved_bytes=16384
            )

        metrics = SimpleNamespace(UpdateMetrics=Base)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(probe, "gc", gc),
            patch.object(probe, "_memory", memory),
            patch.object(clean.receive_rank, "run", run),
        ):
            directory = Path(tmp)
            try:
                probe.measure(None, 3, directory, True, metrics, None, freeze=freeze)
            finally:
                self.assertIs(metrics.UpdateMetrics, Base)
                if fail:
                    self.assertEqual(list(directory.iterdir()), [])
            data = json.loads((directory / "freeze-counts.json").read_bytes())
            original = json.loads((directory / "gc-counts.json").read_bytes())
            self.assertEqual(probe.validate(data, 3, freeze), original)
        return events

    def test_schedule(self):
        for freeze in (True, False):
            expected = []
            for step in range(201, 401):
                if step in clean.POINTS:
                    if freeze and step == 400:
                        expected.append(("unfreeze", step))
                    expected.extend([("collect", step)] * (1 + (step == 400)))
                    if freeze and step == 220:
                        expected.append(("freeze", step))
                    expected.append(("sample", step))
                expected.append(("end", step))
            self.assertEqual(self.run_case(freeze), expected)
            self.assertFalse(self.collector.frozen)

    def test_cleanup(self):
        for failure in ("trainer", "freeze", "collect", "unfreeze"):
            with (
                self.subTest(failure=failure),
                self.assertRaisesRegex(RuntimeError, failure),
            ):
                self.run_case(True, failure)
            self.assertFalse(self.collector.frozen)
        for failure in ("incomplete", "thresholds", "garbage", "disabled"):
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                self.run_case(True, failure)
            self.assertFalse(self.collector.frozen)

    def test_foreign_frozen_objects_untouched(self):
        for freeze in (False, True):
            with self.assertRaises(ValueError):
                self.run_case(freeze, "foreign")
            self.assertEqual(self.collector.frozen, 10)
            self.assertEqual(self.collector.events, [])
        with self.assertRaises(ValueError):
            probe.measure(None, 0, None, False, None, None, freeze=True)


if __name__ == "__main__":
    unittest.main()
