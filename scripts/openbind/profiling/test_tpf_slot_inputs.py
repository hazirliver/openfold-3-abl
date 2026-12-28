"""Small CPU checkpoint tests for the input byte observer."""

import json
import tempfile
import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_slot_observer as fixture
from scripts.openbind.profiling import tpf_slot_inputs as probe

slots = probe.slots


def example(recycles=1):
    return dict(
        fixture.example(recycles),
        input_content_checks=160,
        input_copies=320,
        input_retained_bytes=14040 * 2**20,
        input_released=32,
        host_memory_samples=640,
        min_host_headroom_bytes=48 * slots.GIB,
        verified_q=32,
        verified_k=32,
        verified_v=32,
        verified_mask=32,
        verified_bias=32,
    )


class ProofTests(unittest.TestCase):
    def test_exact_counts_and_original_guards(self):
        for cycles in range(4):
            row = json.loads(json.dumps(example(cycles)))
            self.assertIs(probe.validate(row), row)
            with self.assertRaises(ValueError):
                slots.validate(row)
        for key in example():
            with self.subTest(field=key), self.assertRaises(ValueError):
                probe.validate(example() | {key: False})
        for change in (
            dict(verified_k=31),
            dict(verified_lse=31),
            dict(rng_checks=0),
            dict(input_content_checks=32),
            dict(input_copies=319),
            dict(input_retained_bytes=32 * 439 * 2**20),
            dict(min_host_headroom_bytes=probe.HOST_HEADROOM - 1),
            dict(host_memory_samples=639),
            dict(min_free_bytes=slots.HEADROOM - 1),
            dict(input_released=31),
            dict(extra=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(example() | change)
        with self.assertRaises(ValueError):
            probe.validate(fixture.example())
        with self.assertRaises(ValueError):
            probe.validate(example(), crop=4)

    def test_ancestor_limits_and_missing_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cgroup.controllers").touch()
            parent = root / "group"
            leaf = parent / "rank"
            leaf.mkdir(parents=True)
            membership = root / "membership"
            membership.write_text("0::/group/rank\n")
            groups = probe._groups(root, membership)
            self.assertEqual(groups, (leaf, parent, root))
            for group in (leaf, parent):
                (group / "memory.max").write_text("max\n")
                (group / "memory.current").write_text("25")
            with self.assertRaises(ValueError):
                probe._headroom(groups)
            (leaf / "memory.high").write_text("100")
            (parent / "memory.max").write_text("85")
            self.assertEqual(probe._headroom(groups), 60)
            (leaf / "memory.current").write_text("79")
            self.assertEqual(probe._headroom(groups), 21)
            membership.write_text("0::/../\n")
            with self.assertRaises(ValueError):
                probe._groups(root, membership)

    def test_scoped_registration_on_failure(self):
        original = slots._Tracker

        def fail(model, crop):
            self.assertIs(slots._Tracker, probe._Tracker)
            raise ValueError("setup")

        with (
            patch.object(slots, "install", fail),
            self.assertRaisesRegex(ValueError, "setup"),
        ):
            probe.install(None)
        self.assertIs(slots._Tracker, original)


@unittest.skipUnless(find_spec("torch"), "CPU torch unavailable")
class ReplayTests(unittest.TestCase):
    step = fixture.ReplayTest.step
    restored = fixture.ReplayTest.restored

    def setUp(self):
        fixture.ReplayTest.setUp(self)
        self.enterContext(patch.object(probe, "_groups", return_value=()))
        self.free = self.enterContext(
            patch.object(probe, "_headroom", return_value=48 * slots.GIB)
        )

    def attach(self, provider=fixture.memory):
        tracker = probe._Tracker(4, self.x.device, self.ext, provider)
        self.addCleanup(tracker.remove)
        for i, layer in enumerate(self.layers):
            tracker.bind(layer, i)
        return tracker

    def test_live_launch_coverage_and_early_stop(self):
        import torch

        for cycles, stop in ((0, False), (1, True), (3, True)):
            with torch.random.fork_rng(devices=[]):
                reference = self.step(cycles, early_stop=stop)
            self.calls = 0
            self.free.reset_mock()
            tracker = self.attach()
            actual = self.step(cycles, early_stop=stop)
            self.assertFalse(tracker.inputs)
            proof = tracker.close()
            self.restored(tracker)
            count = len(self.layers)
            self.assertEqual(self.calls, (2 + cycles) * count)
            self.assertEqual(proof["early_stops"], count // 2 if stop else 0)
            self.assertEqual(self.free.call_count, 20 * count)
            self.assertEqual(proof["input_retained_bytes"], count * 780 * 4**2)
            self.assertEqual(proof["input_content_checks"], 5 * count)
            for a, b in zip(actual, reference, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_private_dense_bytes_and_release(self):
        import torch

        tracker = self.attach()
        self.layers[0](self.x)
        (slot,) = tracker.inputs.values()
        self.assertEqual(set(slot), set(probe.OPERANDS))
        self.assertEqual(len({x.data_ptr() for x in slot.values()}), 5)
        self.assertTrue(
            all(
                t.is_contiguous()
                and t.ndim == 1
                and t.device.type == "cpu"
                and t.dtype == torch.uint8
                and not t.is_pinned()
                and not t.requires_grad
                for t in slot.values()
            )
        )
        refs = [weakref.ref(t) for t in slot.values()]
        del slot
        with self.assertRaises(ValueError):
            tracker.close()
        self.assertTrue(all(ref() is None for ref in refs))
        self.restored(tracker)

    def test_postcopy_guard_does_not_pin_bytes_in_exception(self):
        import torch

        tracker = self.attach()
        original = torch.empty
        refs = []

        def observe_allocation(*args, **kwargs):
            tensor = original(*args, **kwargs)
            refs.append(weakref.ref(tensor))
            return tensor

        self.free.side_effect = [48 * slots.GIB, probe.HOST_HEADROOM - 1]
        with patch.object(torch, "empty", observe_allocation):
            try:
                tracker._copy(self.x)
            except ValueError as exc:
                self.assertIn("host pressure", str(exc))
                self.assertEqual(len(refs), 1)
                self.assertIsNone(refs[0]())
            else:
                self.fail("Expected host pressure")

    def test_signed_zero_before_launch_even_when_outputs_match(self):
        import torch

        # A kernel that produces identical output and overwrites its private
        # operands would fool a check performed only after the call.
        owner = self

        class Packed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                q = x.new_zeros(1, 4, 4, 4, 32)
                inputs = [
                    q,
                    q.clone(),
                    q.clone(),
                    torch.zeros(1, 4, 1, 1, 4),
                    x.new_zeros(1, 1, 4, 4, 4),
                ]
                if torch._C._current_graph_task_id() >= 0:
                    inputs[owner.bad].neg_()
                out, shadow = torch.empty_like(q), torch.empty_like(q)
                lse = torch.empty(q.shape[:-1])
                getattr(owner.ext, slots.ENTRY)(*inputs, out, lse, shadow)
                ctx.save_for_backward(out, lse, shadow)
                return out.view(x.shape)

            @staticmethod
            def backward(ctx, dy):
                _ = ctx.saved_tensors
                return dy

        def kernel(*args):
            for t in args[:5]:
                t.zero_()
            owner.kernel(*args)

        def forward(layer, x, **kw):
            return Packed.apply(x)

        with (
            patch.object(type(self.layers[0]), "forward", forward),
            patch.object(self.ext, slots.ENTRY, kernel),
        ):
            for i, label in enumerate(probe.OPERANDS):
                self.bad = i
                self.calls = 0
                tracker = self.attach()
                with (
                    self.subTest(role=label),
                    self.assertRaisesRegex(ValueError, "packed input replay"),
                ):
                    self.step(0)
                self.assertEqual(self.calls, 33)
                self.assertEqual(tracker.counts["verified_" + label], 0)
                self.assertEqual(tracker.counts["input_content_checks"], 5)
                self.assertFalse(tracker.inputs or tracker.saved)
                self.assertTrue(tracker.closed)
                self.assertIs(getattr(self.ext, slots.ENTRY), kernel)

    def test_pressure_and_original_failures_release_all(self):
        for which in ("before", "after", "rng", "shadow", "device"):
            self.changed = which
            if which in ("before", "after"):
                good = [48 * slots.GIB] * (11 if which == "after" else 10)
                self.free.side_effect = [*good, probe.HOST_HEADROOM - 1]
            else:
                self.free.side_effect = None
            sample = list(fixture.memory(None))
            tracker = self.attach(lambda _, sample=sample: tuple(sample))
            if which == "device":
                sample[0] = slots.HEADROOM - 1
            with self.subTest(which=which), self.assertRaises(ValueError):
                self.step(0)
            self.restored(tracker)
            self.assertFalse(tracker.inputs)
            self.assertIsNone(tracker.pending)


if __name__ == "__main__":
    unittest.main()
