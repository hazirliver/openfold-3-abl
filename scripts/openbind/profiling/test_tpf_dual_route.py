"""Pair the real shadow trackers with disposable CPU-only module stand-ins."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind import profiling
from scripts.openbind.profiling import tpf_dual_route as route
from scripts.openbind.profiling.test_tpf_joint_route import example as attention
from scripts.openbind.profiling.test_tpf_tri_route import example as multiplication


def example(recycles=1):
    return dict(
        recycles=recycles,
        attention=attention(recycles),
        multiplication=multiplication(recycles),
    )


class Proof(unittest.TestCase):
    def test_schedule(self):
        for r in (0, 1, 3, 1, 2, 1):
            row = json.loads(json.dumps(example(r)))
            self.assertIs(route.validate(row), row)

    def test_invalid(self):
        for row in (
            None,
            {},
            example() | dict(recycles=True),
            example() | dict(recycles=1.0),
            example() | dict(recycles=2),
            example() | dict(extra=1),
            example() | dict(attention=attention(2)),
            example() | dict(multiplication=multiplication(2)),
            example() | dict(attention=attention() | dict(checked_backward=0)),
            example() | dict(multiplication=multiplication(mode="joint")),
            example() | dict(multiplication=multiplication(mode="original")),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                route.validate(row)
        for crop in (384, 768.0):
            with self.assertRaises(ValueError):
                route.validate(example(), crop)
            with self.assertRaises(ValueError):
                route.install(object(), crop=crop)
        with self.assertRaises(ValueError):
            route.install(None)


class Hooks(unittest.TestCase):
    def setUp(self):
        a, m = route.attention, route.multiplication
        self.model = object()
        self.device = SimpleNamespace(type="cuda", index=0)
        self.current = Mock(return_value=0)
        self.torch = SimpleNamespace(cuda=SimpleNamespace(current_device=self.current))
        forward, backward, adapter, stock = (SimpleNamespace() for _ in range(4))
        self.native = (
            (forward, a.FORWARD),
            (forward, a.PLAIN),
            (backward, a.BACKWARD),
            (adapter, m.FORWARD),
            (stock, m.BACKWARD),
        )
        self.original = Mock()
        for module, key in self.native:
            setattr(module, key, self.original)
        adapter._get_ext = lambda: stock
        candidate = [SimpleNamespace(**{k: Mock()}) for k in (a.FORWARD, a.BACKWARD)]
        loaded = (object(), object())
        self.loader = Mock(return_value=loaded)
        self.enterContext(
            patch.object(
                profiling,
                "tpf_dual_build",
                SimpleNamespace(multiplication=self.loader),
                create=True,
            )
        )

        def arm(model, *, crop):
            self.assertIs(model, self.model)
            self.a = a._Probe(
                self.torch, self.device, crop, (forward, backward), candidate
            )
            self.addCleanup(self.a.remove)
            return self.a

        def project(model, *modules, crop, mode):
            self.assertIs(model, self.model)
            self.assertEqual(modules, loaded)
            self.assertEqual(mode, "shadow")
            self.m = m._Probe(
                self.torch, self.other, crop, adapter, stock, object(), mode
            )
            self.addCleanup(self.m.remove)
            return self.m

        self.other = self.device
        self.enterContext(patch.object(a, "install", arm))
        self.enterContext(patch.object(m, "install", project))

    def attach(self, r=1):
        tracker = route.install(self.model)
        for module, key in self.native:
            self.assertIsNot(getattr(module, key), self.original)
        for hook, row in ((self.a, attention(r)), (self.m, multiplication(r))):
            hook.counts.update({k: row[k] for k in hook.counts})
        return tracker

    def restored(self):
        for module, key in self.native:
            self.assertIs(getattr(module, key), self.original)

    def test_five_updates(self):
        for r in (1, 3, 1, 2, 1):
            tracker = self.attach(r)
            self.assertEqual(tracker.close(), example(r))
            self.restored()
            tracker.remove()
            with self.assertRaises(ValueError):
                tracker.close()

    def test_loader_failure(self):
        self.loader.side_effect = RuntimeError("load failed")
        with self.assertRaises(RuntimeError):
            route.install(self.model)
        self.restored()

    def test_device_guards(self):
        self.other = SimpleNamespace(type="cuda", index=1)
        with self.assertRaises(ValueError):
            route.install(self.model)
        self.restored()
        self.other = self.device
        tracker = self.attach()
        self.current.return_value = 1
        with self.assertRaises(ValueError):
            tracker.close()
        self.restored()

    def test_abort_and_incomplete(self):
        tracker = self.attach()
        tracker.remove()
        tracker.remove()
        self.restored()
        for arm in ("a", "m"):
            tracker = self.attach()
            getattr(self, arm).failed = True
            with self.assertRaises(ValueError):
                tracker.close()
            self.restored()
        tracker = self.attach()
        self.m.counts.update({k: multiplication(2)[k] for k in self.m.counts})
        with self.assertRaises(ValueError):
            tracker.close()
        self.restored()


if __name__ == "__main__":
    unittest.main()
