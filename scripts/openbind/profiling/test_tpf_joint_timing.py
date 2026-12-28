"""Offline checks of the single-launch timing path and its public receipts."""

import json
import unittest
from collections import Counter
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_joint_route as smoke
from scripts.openbind.profiling import tpf_joint_route as route
from scripts.openbind.profiling import tpf_joint_timing as timing


def example(recycles=1, *, joint=True):
    return dict(
        version=1,
        crop=768,
        joint=int(joint),
        recycles=recycles,
        forward=104 * (recycles + 2),
        backward=104,
        stock16_forward=16 * (recycles + 2),
        stock16_backward=16,
        joint_forward=104 * (recycles + 2) if joint else 0,
        joint_backward=104 if joint else 0,
    )


class Receipts(unittest.TestCase):
    def test_coverage(self):
        for joint in (False, True):
            for r in range(4):
                proof = json.loads(json.dumps(example(r, joint=joint)))
                self.assertIs(timing.validate(proof, joint=joint), proof)
                with self.assertRaises(ValueError):
                    timing.validate(proof, joint=not joint)
                for k, v in proof.items():
                    for bad in (v + 1, True, float(v)):
                        with (
                            self.subTest(key=k, value=bad),
                            self.assertRaises(ValueError),
                        ):
                            timing.validate(proof | {k: bad}, joint=joint)

    def test_scope(self):
        for row in (
            None,
            {},
            example(-1),
            example(4),
            example() | {"extra": 1},
            smoke.example(),
        ):
            with self.assertRaises(ValueError):
                timing.validate(row, joint=True)
        with patch.object(route, "install") as setup:
            for crop, joint in ((384, True), (768.0, True), (768, 1), (768, None)):
                with self.assertRaises(ValueError):
                    timing.validate(example(), crop, joint=joint)
                with self.assertRaises(ValueError):
                    timing.install(object(), crop, joint=joint)
            with self.assertRaises(ValueError):
                timing.install(None, joint=False)
            setup.assert_not_called()
            setup.side_effect = ValueError("wheel pin")
            for joint in (False, True):
                with self.assertRaisesRegex(ValueError, "wheel pin"):
                    timing.install(object(), joint=joint)


@unittest.skipUnless(find_spec("torch"), "Torch unavailable")
class Routing(unittest.TestCase):
    args = smoke.Native.args

    def setUp(self):
        import torch

        self.t = torch
        self.enterContext(torch.no_grad())
        self.calls = Counter()
        self.stock, self.trial = self.modules(False), self.modules(True)
        self.originals = [vars(m).copy() for m in self.stock]

    def modules(self, joint):
        def native(backward, args):
            self.assertEqual(tuple(map(id, args)), self.ids)
            self.calls[joint, backward, args[0].shape[-1]] += 1

        return (
            SimpleNamespace(
                **{
                    route.FORWARD: lambda *args: native(False, args),
                    route.PLAIN: lambda *args: self.fail("unexpected forward"),
                }
            ),
            SimpleNamespace(**{route.BACKWARD: lambda *args: native(True, args)}),
        )

    def attach(self, joint=True):
        model = object()
        probe = route._Probe(self.t, self.t.device("cpu"), 4, self.stock, self.trial)
        self.addCleanup(probe.remove)
        with patch.object(route, "install", return_value=probe) as setup:
            tracker = timing.install(model, joint=joint)
        setup.assert_called_once_with(model, 768)
        return tracker

    def call(self, backward, args, times=1):
        self.ids = tuple(map(id, args))
        fn = getattr(
            self.stock[backward], route.BACKWARD if backward else route.FORWARD
        )
        for _ in range(times):
            self.assertIsNone(fn(*args))

    def test_single_launch_and_no_tensor_ops(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class MetadataOnly(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                raise AssertionError(f"unexpected tensor operation {func}")

        for joint in (False, True):
            tracker = self.attach(joint)
            self.calls.clear()
            expected = Counter()
            for backward in (False, True):
                for width, sites in ((32, 104), (16, 16)):
                    args = self.args(backward, width)
                    times = sites if backward else sites * 3
                    with MetadataOnly():
                        self.call(backward, args, times)
                    expected[joint and width == 32, backward, width] = times
            self.assertEqual(self.calls, expected)
            with patch.object(
                route, "_crop", side_effect=lambda n: self.assertEqual(n, 4)
            ):
                self.assertEqual(tracker.close(), example(joint=joint) | {"crop": 4})
            self.assertEqual(self.originals, [vars(m) for m in self.stock])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                tracker.close()
            tracker.remove()

    def test_layout_and_plan_rejected_before_launch(self):
        args = self.args(True)
        for joint in (False, True):
            for i, value in (
                (0, args[0][..., :8]),
                (1, args[0]),
                (2, args[2].transpose(1, 3)),
                (12, args[12].float()),
                (16, 768),
                (17, 55),
                (18, True),
            ):
                tracker = self.attach(joint)
                with self.assertRaises(ValueError):
                    self.call(True, (*args[:i], value, *args[i + 1 :]))
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    tracker.close()
        self.assertEqual(self.originals, [vars(m) for m in self.stock])
        self.assertFalse(self.calls)

    def test_abort_and_hook_ownership(self):
        tracker = self.attach()
        with self.assertRaisesRegex(ValueError, "non-shadow"):
            getattr(self.stock[0], route.PLAIN)()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tracker.close()
        tracker = self.attach()
        with (
            patch.object(route, "_stream", side_effect=[0, 1]),
            self.assertRaisesRegex(ValueError, "stream"),
        ):
            self.call(False, self.args(False))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tracker.close()
        tracker = self.attach()
        setattr(self.stock[1], route.BACKWARD, lambda *args: None)
        with self.assertRaisesRegex(ValueError, "hooks"):
            tracker.close()
        tracker = self.attach()
        with (
            patch.object(route, "_crop", side_effect=lambda n: self.assertEqual(n, 4)),
            self.assertRaisesRegex(ValueError, "recycles"),
        ):
            tracker.close()
        tracker = self.attach()
        tracker.remove()
        self.assertEqual(self.originals, [vars(m) for m in self.stock])

    def test_native_failure_does_not_retry_stock(self):
        with patch.object(
            self.trial[0], route.FORWARD, side_effect=RuntimeError("abort")
        ):
            tracker = self.attach()
            with self.assertRaisesRegex(RuntimeError, "abort"):
                self.call(False, self.args(False))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                tracker.close()
        self.assertFalse(self.calls)
        self.assertEqual(self.originals, [vars(m) for m in self.stock])
