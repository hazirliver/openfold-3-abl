"""Offline coverage and hook lifecycle checks for the candidate-only timer."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import tpf_dual_timing as timing
from scripts.openbind.profiling.test_tpf_joint_timing import example as attention
from scripts.openbind.profiling.test_tpf_tri_route import example as multiplication


def example(recycles=1):
    head = dict(version=1, crop=768, recycles=recycles, joint=1)
    row = head.copy()
    for arm, proof in (
        ("attention", attention(recycles)),
        ("multiplication", multiplication(recycles, mode="joint")),
    ):
        for k, value in proof.items():
            if k not in head and k != "shadow":
                row[f"{arm}_{k}"] = value
    return row


class Proof(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(timing.FIELDS[:7], ("recycles", *tuple(example())[4:10]))
        self.assertCountEqual(timing.FIELDS[7:], tuple(example())[10:])
        for r in range(4):
            row = json.loads(json.dumps(example(r)))
            self.assertIs(timing.validate(row, joint=True), row)
            for k, value in row.items():
                for bad in (value + 1, True, float(value)):
                    with self.subTest(r=r, k=k, bad=bad), self.assertRaises(ValueError):
                        timing.validate(row | {k: bad}, joint=True)

    def test_standalone(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import json, sys, tpf_dual_timing as t; "
                "t.validate(json.load(sys.stdin), joint=True)",
            ],
            cwd=Path(timing.__file__).parent,
            input=json.dumps(example()),
            text=True,
            check=True,
        )

    def test_candidate_only(self):
        with patch.object(timing.attention, "install") as setup:
            for crop, joint in ((384, True), (768.0, True), (768, False), (768, 1)):
                with self.assertRaises(ValueError):
                    timing.validate(example(), crop, joint=joint)
                with self.assertRaises(ValueError):
                    timing.install(object(), crop, joint=joint)
            with self.assertRaises(ValueError):
                timing.install(None, joint=True)
            setup.assert_not_called()
        for row in (None, {}, attention(), example() | dict(shadow=0)):
            with self.assertRaises(ValueError):
                timing.validate(row, joint=True)


class Hooks(unittest.TestCase):
    def setUp(self):
        self.model = object()
        self.device = SimpleNamespace(type="cuda", index=0)
        self.current = Mock(return_value=0)
        self.torch = SimpleNamespace(cuda=SimpleNamespace(current_device=self.current))
        a, m = timing.attention.route, timing.multiplication
        forward, backward, adapter, stock = (SimpleNamespace() for _ in range(4))
        self.native = (
            (forward, a.FORWARD),
            (forward, a.PLAIN),
            (backward, a.BACKWARD),
            (adapter, m.FORWARD),
            (stock, m.BACKWARD),
        )
        self.original = Mock()
        for module, name in self.native:
            setattr(module, name, self.original)
        adapter._get_ext = lambda: stock
        modules = (object(), object())
        self.loader = Mock(return_value=modules)
        self.enterContext(
            patch.object(
                profiling,
                "tpf_dual_build",
                SimpleNamespace(multiplication=self.loader),
                create=True,
            )
        )

        def install_attention(model, crop):
            self.assertIs(model, self.model)
            candidate = [
                SimpleNamespace(**{k: Mock()}) for k in (a.FORWARD, a.BACKWARD)
            ]
            probe = a._Probe(
                self.torch, self.device, crop, (forward, backward), candidate
            )
            self.addCleanup(probe.remove)
            return probe

        def install_multiplication(model, *loaded, crop, mode):
            self.assertIs(model, self.model)
            self.assertEqual(loaded, modules)
            self.assertEqual(mode, "joint")
            probe = m._Probe(
                self.torch, self.other, crop, adapter, stock, object(), mode
            )
            self.addCleanup(probe.remove)
            return probe

        self.other = self.device
        self.enterContext(patch.object(a, "install", install_attention))
        self.enterContext(patch.object(m, "install", install_multiplication))

    def attach(self, r=1):
        tracker = timing.install(self.model, joint=True)
        for module, name in self.native:
            self.assertIsNot(getattr(module, name), self.original)
        tracker.a.counts.update({k: attention(r)[k] for k in tracker.a.counts})
        tracker.m.counts.update(timing.multiplication._counts(r, "joint"))
        return tracker

    def restored(self):
        for module, name in self.native:
            self.assertIs(getattr(module, name), self.original)

    def test_timing_receipts(self):
        for r in range(4):
            tracker = self.attach(r)
            self.assertEqual(tracker.close(), example(r))
            self.restored()
            tracker.remove()
            with self.assertRaises(ValueError):
                tracker.close()

    def test_loader_and_device(self):
        self.other = SimpleNamespace(type="cuda", index=1)
        with self.assertRaises(ValueError):
            timing.install(self.model, joint=True)
        self.restored()
        self.loader.side_effect = RuntimeError("build")
        with self.assertRaises(RuntimeError):
            timing.install(self.model, joint=True)
        self.restored()

    def test_active_guards(self):
        tracker = self.attach()
        tracker.remove()
        self.restored()
        for edit in (
            lambda t: setattr(t.a.probe, "_compare_call", None),
            lambda t: setattr(t.a.probe, "failed", True),
            lambda t: setattr(t.m, "mode", "shadow"),
            lambda t: setattr(t.m, "busy", True),
            lambda t: t.a.counts.update(joint_forward=0),
            lambda t: t.m.counts.update(rng_checks=1),
            lambda t: t.m.counts.update(timing.multiplication._counts(2, "joint")),
            lambda t: setattr(self.current, "return_value", 1),
        ):
            tracker = self.attach()
            edit(tracker)
            with self.assertRaises(ValueError):
                tracker.close()
            self.restored()


if __name__ == "__main__":
    unittest.main()
