"""CPU replay and negative coverage for the passive 768 observer."""

import json
import unittest
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_observer as probe

GIB = 2**30


def example(recycles=1):
    calls = (recycles + 2) * 32
    return dict(
        version=1,
        crop=768,
        first_block=32,
        blocks=16,
        slots=32,
        recycles=recycles,
        no_grad=recycles * 32,
        forward=32,
        recompute=32,
        launches=calls,
        rng_checks=calls,
        replay_rng_checks=32,
        verified_outputs=32,
        verified_lse=32,
        verified_shadow=32,
        input_content_checks=0,
        early_stops=0,
        released=32,
        retained_bytes=32 * 297 * 2**20,
        memory_samples=130,
        total_bytes=79 * GIB,
        initial_free_bytes=43 * GIB,
        min_free_bytes=16 * GIB,
        final_free_bytes=16 * GIB,
        full_allocated_bytes=49 * GIB,
        full_reserved_bytes=52 * GIB,
        peak_allocated_bytes=56 * GIB,
        peak_reserved_bytes=60 * GIB,
        alloc_retries=0,
        ooms=0,
    )


class ProofTest(unittest.TestCase):
    def test_counts(self):
        for r in range(4):
            row = json.loads(json.dumps(example(r)))
            self.assertIs(probe.validate(row), row)
        for k, v in example().items():
            for value in (float(v), True, -1):
                with self.subTest(key=k, value=value), self.assertRaises(ValueError):
                    probe.validate(example() | {k: value})
        for change in (
            dict(crop=640),
            dict(slots=31),
            dict(launches=95),
            dict(no_grad=0),
            dict(input_content_checks=32),
            dict(verified_shadow=31),
            dict(early_stops=33),
            dict(retained_bytes=144 * 32 * 2**20),
            dict(min_free_bytes=8 * GIB - 1),
            dict(peak_reserved_bytes=72 * GIB),
            dict(full_allocated_bytes=1),
            dict(ooms=1),
            dict(alloc_retries=1),
            dict(final_free_bytes=15 * GIB),
            dict(unexpected=0),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(example() | change)
        with self.assertRaises(ValueError):
            probe.validate(example(4))

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_wheel(self):
        root = Path(find_spec("turbopairformer").origin).parent
        (forward,) = (root / "_ext").glob("*_forward_sm90a*.so")
        probe._pin(SimpleNamespace(__file__=forward), probe.FORWARD)
        probe._pin(
            SimpleNamespace(__file__=root / "_triangle_attention.py"), probe.ADAPTER
        )


def memory(_):
    return (18 * GIB, 79 * GIB, 32 * GIB, 36 * GIB, 48 * GIB, 51 * GIB, 0, 0)


@unittest.skipUnless(find_spec("torch"), "CPU torch unavailable")
class ReplayTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.x = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        self.changed = None
        self.calls = 0

        def kernel(q, k, v, mask, bias, out, lse, shadow):
            self.calls += 1
            out.copy_(q.transpose(2, 3))
            lse.fill_(2)
            shadow.zero_()
            if torch._C._current_graph_task_id() >= 0:
                if self.changed == "output":
                    out.zero_()
                if self.changed == "lse":
                    lse.add_(1)
                if self.changed == "shadow":
                    shadow.neg_()  # Signed zero is a different byte sequence.
                if self.changed == "rng":
                    torch.rand(1)

        self.kernel = kernel
        ext = self.ext = SimpleNamespace(**{probe.ENTRY: kernel})

        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                q = x.view(1, 4, 4, 4, 32).transpose(2, 3).contiguous()
                mask = torch.zeros(1, 4, 1, 1, 4)
                bias = x.new_zeros(1, 1, 4, 4, 4)
                out, shadow = torch.empty_like(q), torch.empty_like(q)
                lse = torch.empty(q.shape[:-1])
                getattr(ext, probe.ENTRY)(q, q, q, mask, bias, out, lse, shadow)
                ctx.save_for_backward(out, lse, shadow)
                return out.view(x.shape)

            @staticmethod
            def backward(ctx, dy):
                out, _, _ = ctx.saved_tensors
                return dy.reshape(out.shape).reshape(dy.shape)

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mha = torch.nn.Identity()

            def forward(self, x, transpose_bias=False):
                return Function.apply(x)

        self.layers = [Layer() for _ in range(probe.LIMIT)]
        # The stock trace callback may already have wrapped triangle instances.
        original = self.layers[4].forward

        @wraps(original)
        def marker(*args, **kw):
            return original(*args, **kw)

        self.marker = self.layers[4].forward = marker

    def attach(self, provider=memory):
        tracker = probe._Tracker(4, self.x.device, self.ext, provider)
        self.addCleanup(tracker.remove)
        for i, layer in enumerate(self.layers):
            tracker.bind(layer, i)
        return tracker

    def restored(self, tracker):
        self.assertIs(getattr(self.ext, probe.ENTRY), self.kernel)
        self.assertTrue(tracker.closed)
        self.assertFalse(tracker.saved)
        self.assertEqual(tracker.bytes, 0)
        for i, layer in enumerate(self.layers):
            if i == 4:
                self.assertIs(layer.forward, self.marker)
            else:
                self.assertNotIn("forward", vars(layer))

    def step(self, cycles, *, early_stop=True, preserve=True):
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        def pair(z, i):
            torch.rand(1)
            z = self.layers[i](z)
            z = self.layers[i + 1](z.transpose(1, 2), transpose_bias=True)
            return z.transpose(1, 2).contiguous()

        z = self.x
        with torch.no_grad():
            for _ in range(cycles):
                for i in range(0, len(self.layers), 2):
                    z = pair(z, i)
        z = z.detach() + self.x
        with set_checkpoint_early_stop(early_stop):
            for i in range(0, len(self.layers), 2):
                z = checkpoint(
                    pair, z, i, use_reentrant=False, preserve_rng_state=preserve
                )
        return (
            z.detach(),
            torch.autograd.grad(z.sum(), self.x)[0],
            torch.get_rng_state(),
        )

    def test_recycles_early_stop_and_unmodified_gradients(self):
        import torch

        for cycles, stop in ((0, False), (1, True), (3, True)):
            with self.subTest(cycles=cycles, stop=stop):
                with torch.random.fork_rng(devices=[]):
                    expected = self.step(cycles, early_stop=stop)
                self.calls = 0
                tracker = self.attach()
                actual = self.step(cycles, early_stop=stop)
                self.assertFalse(tracker.saved)
                row = tracker.close()
                self.assertEqual(row["early_stops"], 16 if stop else 0)
                self.assertEqual(row["recycles"], cycles)
                self.assertEqual(row["launches"], self.calls)
                self.assertEqual(row["retained_bytes"], 32 * 4 * 4 * 4 * 132)
                for a, b in zip(actual, expected, strict=True):
                    self.assertTrue(torch.equal(a, b))
                self.restored(tracker)

    def test_mismatches_and_abort(self):
        for kind in ("output", "shadow", "lse", "rng", "preservation"):
            self.changed = kind
            tracker = self.attach()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.step(0, preserve=kind != "preservation")
            tracker.remove()
            self.restored(tracker)

    def test_identity_and_incomplete_coverage(self):
        for layer, kwargs in ((2, {}), (0, dict(transpose_bias=True))):
            tracker = self.attach()
            with self.assertRaises(ValueError):
                self.layers[layer](self.x, **kwargs)
            tracker.remove()
            self.restored(tracker)
        tracker = self.attach()
        self.layers[0](self.x)
        self.assertEqual(len(tracker.saved), 1)
        with self.assertRaises(ValueError):
            tracker.close()
        self.restored(tracker)

    def test_pressure(self):
        values = list(memory(None))
        values[0] = probe.HEADROOM - 1
        with self.assertRaises(ValueError):
            self.attach(lambda _: values)
        for slot, change in ((0, probe.HEADROOM - 1), (6, 1), (7, 1)):
            sequence = [memory(None)]
            tracker = self.attach(lambda _, sequence=sequence: sequence[0])
            values = list(memory(None))
            values[slot] = change
            sequence[0] = tuple(values)
            with self.assertRaises(ValueError):
                self.layers[0](self.x)
            tracker.remove()
            self.restored(tracker)

    def test_unexpected_launch(self):
        tracker = self.attach()
        with (
            patch.object(self.ext, probe.ENTRY, lambda *a: None),
            self.assertRaises(ValueError),
        ):
            self.layers[0](self.x)
        tracker.remove()
        self.restored(tracker)
