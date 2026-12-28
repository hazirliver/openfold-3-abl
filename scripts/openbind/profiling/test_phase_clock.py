"""CPU-only phase clock replay and private receipt validation."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import phase_clock as probe

BASE = 10**16  # Above the exact integer range of float64.


def example():
    phases = (
        ("wait", 1, 80),
        ("transfer", 81, 90),
        ("ema", 91, 95),
        ("run_trunk", 100, 400),
        ("template", 105, 115),
        ("msa_module", 120, 130),
        ("pairformer_stack", 130, 200),
        ("template", 205, 215),
        ("msa_module", 220, 230),
        ("pairformer_stack", 230, 385),
        ("aux_heads", 390, 398),
        ("_rollout", 410, 490),
        ("sample_diffusion", 412, 488),
        ("_train_diffusion", 490, 510),
        ("loss", 520, 560),
        ("backward", 570, 800),
        ("clip_and_accumulate", 805, 900),
        ("_sync_and_average_grads", 810, 870),
        ("adam", 910, 930),
        ("reset_accumulator", 940, 960),
    )
    spans = []
    for step in range(221, 245):
        offset = 1000 * (step - 221)
        for label, a, b in phases:
            spans.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[BASE + (offset + j) * 1_000_000 for j in (a, b)],
                    cuda_ms=[offset + j + 2.0 for j in (a, b)],
                )
            )
    return dict(
        version=1,
        start_ns=[BASE, BASE + 10],
        end_ns=[BASE + 24_000_000_020, BASE + 24_000_000_040],
        elapsed_ms=24000.0,
        drift_ns=25,
        uncertainty_ns=10,
        spans=spans,
    )


class ReceiptTest(unittest.TestCase):
    def test_conversion_and_nested_entry_order(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        self.assertEqual({s["label"] for s in row["spans"]}, probe.LABELS)
        self.assertEqual(probe.host_ns(row, 0), BASE + 5)
        self.assertEqual(probe.host_ns(row, 12000.0), BASE + 12_000_000_017)
        self.assertEqual(probe.host_ns(row, 24000.0), BASE + 24_000_000_030)
        for x in (-1.0, True, 24000.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                probe.host_ns(row, x)
        # Rounded GPU endpoints can coincide, especially on a long trace.
        row["spans"][4]["cuda_ms"] = [117.0, 117.0]
        probe.validate(row)

    def test_reject_corrupt_records(self):
        for path, value in (
            (("version",), True),
            (("rank",), 0),
            (("drift_ns",), 26),
            (("uncertainty_ns",), 9),
            (("start_ns", 1), BASE - 1),
            (("end_ns", 0), BASE + 1),
            (("elapsed_ms",), float("inf")),
            (("spans", 0, "step"), 220),
            (("spans", 2, "step"), 222),
            (("spans", 2, "label"), "unexpected"),
            (("spans", 2, "extra"), 1),
            (("spans", 2, "cuda_ms", 1), float("nan")),
            (("spans", 3, "cuda_ms", 1), 220.0),
            (("spans", 4, "host_ns", 1), BASE + 405_000_000),
            (("spans", 4, "cuda_ms", 1), 401.0),
            (("spans", 4, "cuda_ms", 0), 105.0 - 1.0),
            (("spans", 5, "host_ns", 0), BASE + 110_000_000),
            (("spans", 5, "cuda_ms", 0), 116.0),
            (("spans", 0, "cuda_ms", 0), 0.0),
            (("spans", -1, "host_ns", 1), BASE + 25_000_000_000),
            (("spans", -1, "cuda_ms", 1), 24001.0),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(row)
        for missing in (221, 231, 244):
            row = example()
            row["spans"] = [s for s in row["spans"] if s["step"] != missing]
            with self.assertRaises(ValueError):
                probe.validate(row)


class FakeCuda:
    def __init__(self):
        self.now = BASE
        self.stream = object()
        self.drains = self.syncs = self.reads = self.marks = 0

    def current_stream(self, device):
        return self.stream

    def synchronize(self, device):
        self.drains += 1
        self.now += 1_000_000

    def Event(self, *, enable_timing):
        if enable_timing is not True:
            raise AssertionError("Missing event timing")
        cuda = self

        class Event:
            def record(self, stream):
                if stream is not cuda.stream:
                    raise AssertionError("Incorrect current stream")
                cuda.marks += 1
                self.stamp = cuda.now + 10
                cuda.now += 20

            def synchronize(self):
                cuda.syncs += 1
                cuda.now += 80

            def elapsed_time(self, end):
                if cuda.syncs != 2:
                    raise AssertionError("Read before final calibration")
                cuda.reads += 1
                return (end.stamp - self.stamp) / 1e6

        return Event()


class ClockTest(unittest.TestCase):
    def setUp(self):
        self.cuda = FakeCuda()
        modules = patch.dict(sys.modules, torch=SimpleNamespace(cuda=self.cuda))
        modules.start()
        self.addCleanup(modules.stop)
        timer = patch.object(probe, "perf_counter_ns", lambda: self.cuda.now)
        timer.start()
        self.addCleanup(timer.stop)
        self.clock = probe.Clock(0)

    def test_only_endpoint_syncs_and_deferred_reads(self):
        for step in range(221, 245):
            with self.clock.span(step, "run_trunk"):
                with self.clock.span(step, "template"):
                    self.cuda.now += 1_000_000
                with self.clock.span(step, "pairformer_stack"):
                    self.cuda.now += 2_000_000
            with self.assertRaises(RuntimeError), self.clock.span(step, "loss"):
                raise RuntimeError("Example error")
        self.assertEqual(self.cuda.drains, 1)
        self.assertEqual(self.cuda.syncs, 1)
        self.assertEqual(self.cuda.reads, 0)
        row = self.clock.finish()
        self.assertEqual(self.cuda.drains, 1)
        self.assertEqual(self.cuda.syncs, 2)
        self.assertEqual(self.cuda.marks, 2 + 24 * 8)
        self.assertEqual(self.cuda.reads, 1 + 24 * 8)
        self.assertEqual(row["uncertainty_ns"], 50)
        self.assertEqual(row["drift_ns"], 0)
        self.assertEqual(
            [s["label"] for s in row["spans"][:4]],
            ["run_trunk", "template", "pairformer_stack", "loss"],
        )
        probe.validate(json.loads(json.dumps(row)))
        with self.assertRaises(ValueError):
            self.clock.finish()
        with self.assertRaises(ValueError), self.clock.span(244, "wait"):
            pass

    def test_bad_scope_and_stream_change(self):
        for step, label in ((220, "wait"), (245, "ema"), (225, "private")):
            with self.assertRaises(ValueError), self.clock.span(step, label):
                pass
        with self.clock.span(221, "backward"):
            with self.assertRaises(ValueError):
                self.clock.finish()
            with self.assertRaises(ValueError), self.clock.span(222, "loss"):
                pass
        self.cuda.stream = object()
        with self.assertRaises(ValueError), self.clock.span(222, "loss"):
            pass


if __name__ == "__main__":
    unittest.main()
