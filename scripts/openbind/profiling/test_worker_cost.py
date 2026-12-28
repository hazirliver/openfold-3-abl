"""Exercise worker-local profiling without importing a data or model package."""

import json
import pickle
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from threading import Event, Thread
from time import sleep
from types import FunctionType, ModuleType
from unittest.mock import patch

from scripts.openbind.profiling import worker_cost as wc

TARGET = "openfold3.core.data.framework.single_datasets.base_of3"
PRIVATE = "PRIVATE_SAMPLE_DO_NOT_EXPORT"


def seed(worker_id, *, events):
    events.append(worker_id)


def helper(value):
    return value, sum(range(10))


def dataset():
    class Synthetic:
        def create_structure_features(self, value):
            return helper(value)

        def create_msa_features(self, *, value):
            return value.upper()

        def create_template_features(self, value):
            return value

    module = ModuleType(TARGET)
    module.BaseOF3Dataset = Synthetic
    return module


def worker(folder, rank):
    init = partial(
        wc.install,
        folder=folder,
        rank=rank,
        original=partial(seed, events=[]),
    )
    # A spawn-based DataLoader needs to serialize its initializer.
    init = pickle.loads(pickle.dumps(init))
    module = dataset()
    with patch.dict(sys.modules, {TARGET: module}):
        init(0)
    return module.BaseOF3Dataset, init.keywords["original"].keywords["events"]


class WorkerCostTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "private_folder"

    def test_window_and_attribution(self):
        for rank in range(8):
            cls, events = worker(self.root, rank)
            item = cls()
            self.assertEqual(events, [0])
            before = cls.create_structure_features.__wrapped__
            for draw in range(1, 50):
                self.assertEqual(item.create_structure_features(PRIVATE), (PRIVATE, 45))
                self.assertEqual(item.create_msa_features(value=PRIVATE), PRIVATE)
                self.assertEqual(item.create_template_features(PRIVATE), PRIVATE)
                if draw in (20, 21, 44, 49):
                    count = len(list(self.root.glob(f"rank-{rank}-*")))
                    self.assertEqual(count, min(draw - 20, 24) * 2)
                if draw >= 44:
                    self.assertIs(cls.create_structure_features, before)
            self.assertEqual(events, [0])
        files = list(self.root.iterdir())
        self.assertEqual(len(files), 384)
        summary = wc.summarize(self.root)
        self.assertEqual(summary["receipts"], 384)
        self.assertEqual(summary["structure"]["samples"], 192)
        for stage in ("structure", "msa"):
            result = summary[stage]
            self.assertAlmostEqual(result["mean_ms"], result["total_s"] * 1000 / 192)
            self.assertGreater(result["total_s"], 0)
            diag = result["diagnostics"]
            self.assertEqual(diag["anomalous_samples"], 0)
            self.assertGreaterEqual(diag["profile_window_s"], result["total_s"])
            for order in ("self", "inclusive"):
                numbers = [row[f"{order}_s"] for row in result[f"top_{order}"]]
                self.assertEqual(numbers, sorted(numbers, reverse=True))
        entries = {r["function"]: r for r in summary["structure"]["top_self"]}
        self.assertEqual(entries["helper"]["file"], "test_worker_cost.py")
        self.assertEqual(entries["helper"]["calls"], 192)
        self.assertEqual(entries["builtins.sum"]["calls"], 192)
        self.assertEqual(entries["builtins.sum"]["file"], "builtin")
        self.assertGreater(
            entries["helper"]["inclusive_s"], entries["helper"]["self_s"]
        )
        self.assertAlmostEqual(
            entries["create_structure_features"]["inclusive_s"],
            summary["structure"]["total_s"],
            places=6,
        )
        self.assertIn("str.upper", json.dumps(summary["msa"]))
        text = json.dumps(summary) + "".join(p.read_text() for p in files)
        for token in (PRIVATE, "private_folder", "/", "disable", "template_features"):
            self.assertNotIn(token, text)

    def test_generated_labels_and_arguments(self):
        # A data-dependent code name and filename must stay local.
        foreign = FunctionType(
            helper.__code__.replace(
                co_filename=f"/private/{PRIVATE}.py", co_name=PRIVATE
            ),
            globals(),
        )
        cls, _ = worker(self.root, 0)
        with patch(f"{__name__}.helper", foreign):
            for _ in range(21):
                cls().create_structure_features(PRIVATE)
                cls().create_msa_features(value=PRIVATE)
        text = "".join(p.read_text() for p in self.root.iterdir())
        self.assertIn("generated", text)
        self.assertNotIn(PRIVATE, text)
        self.assertEqual(
            wc._label("<method 'read' of '/private/path' objects>", set()),
            ("builtin", 0, "unknown"),
        )

    def test_out_of_order_or_wrong_worker(self):
        with self.assertRaises(ValueError):
            wc.install(1, original=None, rank=0, folder=self.root)
        cls, _ = worker(self.root, 0)
        with self.assertRaises(ValueError):
            cls().create_msa_features(value=PRIVATE)

    def test_background_feeder(self):
        start, done = Event(), Event()

        def feeder():
            if start.wait(3):
                for _ in range(18):
                    sleep(0.0001)
                    sum(range(10))
                done.set()

        def foreground():
            start.set()
            for _ in range(9):
                sleep(0.0001)
            return done.wait(3)

        thread = Thread(target=feeder)
        thread.start()
        try:
            completed, entries, elapsed, excluded = wc._measure(foreground, (), {})
        finally:
            thread.join(4)
        self.assertTrue(completed)
        self.assertGreater(excluded, 0)
        calls = {entry.code: entry.callcount for entry in entries}
        self.assertEqual(calls["<built-in method time.sleep>"], 9)
        self.assertNotIn("<built-in method builtins.sum>", calls)
        self.assertEqual(calls[foreground.__code__], 1)
        self.assertGreater(elapsed, 0)
        self.assertTrue(all(e.calls is None for e in entries))
        self.assertTrue(all(0 <= e.inlinetime <= e.totaltime for e in entries))

    def _grid(self):
        rows = [["example.py", 1, "example", 1, 5, 5]]
        self.root.mkdir()
        for rank in range(8):
            for step in range(221, 245):
                for stage in ("structure", "msa"):
                    path = wc._path(self.root, rank, step, stage)
                    receipt = dict(
                        key=[rank, step, stage],
                        elapsed_ns=10,
                        other_thread_events=0,
                        rows=rows,
                        counters=wc._counters(rows),
                    )
                    path.write_text(json.dumps(receipt))
        return path, receipt

    def test_report_inversions_without_clipping(self):
        path, receipt = self._grid()
        receipt["rows"][0][4:] = [7, 3]
        receipt["rows"].append(["builtin", 0, "unused", 0, 0, 0])
        receipt["other_thread_events"] = 43
        receipt["counters"] = wc._counters(receipt["rows"])
        path.write_text(json.dumps(receipt))
        result = wc.summarize(self.root)["msa"]
        diag = result["diagnostics"]
        self.assertEqual(diag["self_gt_inclusive_rows"], 1)
        self.assertEqual(diag["self_gt_inclusive_ns"], 4)
        self.assertEqual(diag["zero_call_rows"], 1)
        self.assertEqual(diag["anomalous_samples"], 1)
        self.assertEqual(diag["other_thread_samples"], 1)
        self.assertEqual(diag["other_thread_events"], 43)
        self.assertEqual(result["calls"], 192)
        self.assertEqual(result["total_s"], (191 * 5 + 7) / 1e9)
        self.assertEqual(result["top_self"][0]["inclusive_s"], (191 * 5 + 3) / 1e9)

    def test_bad_numeric_evidence(self):
        path, receipt = self._grid()
        for values in (
            (True, 5, 5),
            (1, PRIVATE, 1),
            (1, -1, 5),
            (0, 0, 1),
            (1, 11, 11),
            (1, 1, 12),
        ):
            receipt["rows"][0][3:] = values
            receipt["counters"] = wc._counters(receipt["rows"])
            path.write_text(json.dumps(receipt))
            with self.subTest(values=values), self.assertRaises(ValueError) as caught:
                wc.summarize(self.root)
            message = str(caught.exception)
            self.assertIn("bad_type_rows", message)
            self.assertNotIn(PRIVATE, message)
            self.assertNotIn("example", message)
            self.assertNotIn(str(self.root), message)

    def test_completeness_and_sanitization(self):
        path, _ = self._grid()
        self.assertEqual(wc.summarize(self.root)["msa"]["calls"], 192)
        extra = self.root / "unexpected"
        extra.touch()
        with self.assertRaises(ValueError):
            wc.summarize(self.root)
        extra.unlink()
        original = path.read_text()
        for bad in (
            original.replace("244", "245"),
            original.replace("example.py", "/private/example.py"),
            original.replace('"example"', '"untrusted text"'),
            original.replace('"calls": 1', '"calls": 2'),
            original.replace("5, 5", "7, 5"),
        ):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                wc.summarize(self.root)
        path.unlink()
        with self.assertRaises(ValueError):
            wc.summarize(self.root)


if __name__ == "__main__":
    unittest.main()
