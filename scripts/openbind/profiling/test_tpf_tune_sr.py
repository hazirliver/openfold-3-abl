"""Exercise SR replay controls offline, with no CUDA build or device."""

import hashlib
import importlib.util
import itertools
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.openbind.profiling import tpf_tune_sr as sr

TPF = importlib.util.find_spec("turbopairformer")


class TestTuneSR(unittest.TestCase):
    def test_index_identity(self):
        # Match the exact generated C++ expression including its unsigned mask.
        self.assertIn(b"static_assert(kThreadsWg == 256);", sr.INSERT)
        self.assertIn(b"int(threadIdx.x & (kThreadsWg - 1u))", sr.INSERT)
        for tid in range(256):
            self.assertEqual(tid & 255, tid)
            for size in (128, 256, 2048):
                self.assertEqual(
                    list(range(tid & 255, size, 256)), list(range(tid, size, 256))
                )

    def test_reject_other_source(self):
        with self.assertRaisesRegex(ValueError, "Unexpected TPF source"):
            sr.transform(b"")

    @unittest.skipUnless(TPF, "TPF source unavailable")
    def test_exact_installed_transform(self):
        package = Path(TPF.origin).parent
        original = (package / sr.SOURCE).read_bytes()
        changed = sr.transform(original)
        self.assertEqual(hashlib.sha256(changed).hexdigest(), sr.BOUNDED)
        self.assertEqual(changed.count(sr.INSERT), 1)
        # Invert only the generated identifier within this kernel. Require
        # identical bytes in the rest of the file, including the SPDX header.
        begin = changed.index(b"void turbopairformer_sr_leaf_kernel(")
        end = changed.index(b"\n}\n", begin)
        leaf = changed[begin:end].replace(sr.INSERT, b"")
        self.assertEqual(leaf.count(b"tid"), 7)
        restored = (
            changed[:begin] + leaf.replace(b"tid", b"threadIdx.x") + changed[end:]
        )
        self.assertEqual(restored, original)
        with self.assertRaises(ValueError):
            sr.transform(changed)
        (wheel,) = (package / "_ext").glob("*dq_dbias_sm90a*.so")
        self.assertEqual(sr.digest(wheel), sr.WHEEL)

    def test_dispatch_and_restoration(self):
        device = SimpleNamespace(_EXTENSION=None)
        launch = Mock()
        module = SimpleNamespace(**{sr.ENTRY: launch})
        q = SimpleNamespace(shape=(1, 640, 4, 640, 32))
        outputs = [Mock() for _ in range(4)]

        def backward(y):
            args = [q, *([None] * 7), *outputs, *([None] * 4), 640, 160, 1]
            getattr(device._EXTENSION, sr.ENTRY)(*args)
            return outputs

        values = sr.evaluate(device, module, Mock(), backward, 640)
        self.assertEqual(values[1:], tuple(outputs))
        for output in outputs:
            output.fill_.assert_called_once()
        launch.assert_called_once()
        self.assertIsNone(device._EXTENSION)
        self.assertIs(getattr(module, sr.ENTRY), launch)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            sr.evaluate(device, module, Mock(), lambda y: outputs, 640)
        with self.assertRaisesRegex(ValueError, "shape"):
            sr.evaluate(device, module, Mock(), backward, 768)
        self.assertIsNone(device._EXTENSION)
        self.assertIs(getattr(module, sr.ENTRY), launch)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_exact_including_bias_and_signed_zero(self):
        import torch

        inputs = [torch.tensor([0.0, 1.0]) for _ in sr.LABELS]
        sr.exact(inputs, [x.clone() for x in inputs])
        for i, label in enumerate(sr.LABELS):
            candidate = [x.clone() for x in inputs]
            candidate[i][0] = -0.0
            with self.assertRaisesRegex(ValueError, label):
                sr.exact(inputs, candidate)
        for bad in (torch.tensor([float("inf"), 1.0]), torch.zeros(2)):
            with self.assertRaises(ValueError):
                sr.exact([bad] * 5, [bad] * 5)

    def test_time_order_dispatch_warmup_and_paired_ratios(self):
        device = SimpleNamespace(_EXTENSION=None)
        device.load_extension = lambda: device._EXTENSION
        modules = dict(wheel=4, stock=2, bounded=1)
        clock = 0
        observed = []

        class Event:
            def __init__(self, enable_timing):
                self.time = None

            def record(self):
                self.time = clock

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.time - self.time

        def forward():
            nonlocal clock
            observed.append(device._EXTENSION)
            clock += 10 if len(observed) <= 12 else 1
            return 1

        def backward(y):
            nonlocal clock
            clock += device._EXTENSION

        torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event))
        result = sr.measure(torch, device, modules, forward, backward)
        self.assertIsNone(device._EXTENSION)
        self.assertEqual(len(observed), (4 + 24) * 3)
        self.assertEqual(
            observed[12:], [modules[a] for order in result["orders"] for a in order]
        )
        self.assertEqual(
            Counter(result["orders"]), dict.fromkeys(itertools.permutations(sr.ARMS), 4)
        )
        for arm, duration in modules.items():
            row = [1, duration, duration + 1]
            self.assertEqual(result["samples_ms"][arm], [row] * 24)
            self.assertEqual(result["median_ms"][arm], row)
        ratios = result["median_paired_speedup"]
        self.assertEqual(ratios["bounded_vs_wheel"], [1, 4, 2.5])
        self.assertEqual(ratios["bounded_vs_stock"], [1, 2, 1.5])

    def test_profile_brackets_one_dispatch(self):
        device = SimpleNamespace(_EXTENSION=None)
        cuda = Mock()
        cuda.nvtx.range = lambda label: nullcontext()
        observed = []

        def backward(y):
            self.assertEqual(device._EXTENSION, 1)
            profiler = cuda.cudart()
            observed.append(
                profiler.cudaProfilerStart.called
                and not profiler.cudaProfilerStop.called
            )
            return [1] * 4

        torch = SimpleNamespace(cuda=cuda)
        sr.profile_once(torch, device, 1, Mock(), backward)
        self.assertEqual(observed, [False] * 4 + [True])
        cuda.cudart().cudaProfilerStart.assert_called_once()
        cuda.cudart().cudaProfilerStop.assert_called_once()
        self.assertIsNone(device._EXTENSION)


if __name__ == "__main__":
    unittest.main()
