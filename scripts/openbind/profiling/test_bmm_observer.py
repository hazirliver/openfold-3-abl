"""Synthetic module tests for scoped dispatch and checkpoint replay."""

import gc
import json
import unittest
import weakref
from copy import deepcopy
from importlib.util import find_spec

from scripts.openbind.profiling import bmm_observer as observer
from scripts.openbind.profiling import check_bmm_pack as probe


def example(crop=768):
    """Construct a full match from the independent 9388 operand specification."""
    records = []

    def layout(dtype, stride):
        return dict(shape=[128, crop, crop], dtype=dtype, stride=stride)

    for i in range(8):
        swapped = bool(i % 2)
        calls = []
        for spec in probe.expected_calls(swapped, crop):
            strides = spec["strides"] + [[crop * crop, crop, 1]]
            calls.append([layout(spec["dtype"], s) for s in strides])
        visits = [
            dict(phase="forward", calls=calls[:1], hooked=True, upstream=None),
            dict(phase="recompute", calls=calls[1:2], hooked=False, upstream=None),
            dict(
                phase="backward",
                calls=calls[2:],
                hooked=False,
                upstream=layout("float32", [1, crop * 128, 128]),
            ),
        ]
        records.append(dict(block=i // 2, swapped=swapped, visits=visits))
    summary = dict(
        sites=8,
        matched_sites=8,
        matches=True,
        forward=8,
        recompute=8,
        backward=16,
        no_grad=0,
        deviations={},
    )
    return dict(version=1, crop=crop, sites=records, summary=summary)


class ReceiptTest(unittest.TestCase):
    def test_portable_schema(self):
        row = json.loads(json.dumps(example()))
        self.assertTrue(observer.validate(row)["matches"])
        for path, value in (
            (("version",), True),
            (("crop",), 384),
            (("extra",), "PRIVATE"),
            (("sites", 1, "swapped"), 1),
            (("sites", 0, "visits", 1, "calls", 0, 0, "shape"), [1, 2, -1]),
            (("sites", 0, "visits", 1, "calls", 0, 0, "stride"), [1, 128, 42]),
            (("sites", 1, "visits", 2, "upstream", "dtype"), "PRIVATE"),
            (("sites", 2, "visits", 2, "calls", 0, 1, "dtype"), "float32"),
            (("summary", "matches"), 1),
            (("summary", "deviations"), {"extra": 1}),
        ):
            bad = deepcopy(row)
            dst = bad
            for key in path[:-1]:
                dst = dst[key]
            dst[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                observer.validate(bad)

    def test_valid_mismatch(self):
        row = example()
        row["sites"][2]["visits"][2]["calls"][1][1]["stride"] = [1, 128, 128 * 768]
        row["summary"].update(deviations={"stride": 1}, matches=False, matched_sites=7)
        self.assertFalse(observer.validate(row)["matches"])
        row["summary"]["deviations"]["stride"] = True
        with self.assertRaises(ValueError):
            observer.validate(row)


def build():
    import torch
    from torch import nn

    class Projection(nn.Module):
        def __init__(self, outgoing):
            super().__init__()
            self._outgoing = outgoing

        def _combine_projections(self, a, b):
            left, right = (0, 3, 1, 2), (0, 3, 2, 1)
            if not self._outgoing:
                left, right = right, left
            z = torch.einsum("...ij,...jk->...ik", a.permute(left), b.permute(right))
            return z.permute(0, 2, 3, 1)

        def forward(self, a, b):
            return nn.functional.layer_norm(self._combine_projections(a, b), (128,))

    root = nn.Module()
    current = root
    for name in observer.STACK.split("."):
        current.add_module(name, nn.Module())
        current = current.get_submodule(name)
    current.blocks = nn.ModuleList()
    layers = []
    for _ in range(4):
        block = nn.Module()
        block.pair_stack = nn.Module()
        for i, name in enumerate(observer.SITES):
            layer = Projection(not i)
            layers.append(layer)
            block.pair_stack.add_module(name, layer)
        current.blocks.append(block)
    root.unrelated = Projection(True)
    return root, layers


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class ObservationTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model, self.layers = build()
        self.data = probe.fixture("cpu", 8)

    def observe(self):
        tracker = observer.install(self.model, 8)
        self.addCleanup(tracker.remove)
        return tracker

    def run_trial(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        from torch.utils.checkpoint import checkpoint

        x, y, u = self.data
        with torch.autocast("cpu", torch.bfloat16):
            with torch.autocast("cpu", enabled=False):
                outputs = tuple(
                    checkpoint(layer, x, y, use_reentrant=False)
                    for layer in [*self.layers, self.model.unrelated]
                )
            grads = torch.autograd.grad(
                outputs, (x, y), grad_outputs=[u] * len(outputs)
            )
        self.assertIsNone(_get_current_dispatch_mode())
        return (*outputs, *grads)

    def test_observes_without_mutating(self):
        import torch

        before = torch.get_rng_state()
        baseline = self.run_trial()
        tracker = self.observe()
        self.assertNotIn("_combine_projections", vars(self.model.unrelated))
        observed = self.run_trial()
        probe.same(baseline, observed)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        row = tracker.close()
        self.assertEqual(row, example(8))
        self.assertTrue(observer.validate(row, 8)["matches"])
        self.assertNotIn("Projection", json.dumps(row))
        for layer in self.layers:
            self.assertNotIn("_combine_projections", vars(layer))
        probe.same(baseline, self.run_trial())
        self.assertEqual(row, tracker.close())

    def test_no_retained_activations(self):
        import torch

        x, y, u = probe.fixture("cpu", 8)
        tracker = self.observe()
        z = self.layers[0](x, y)
        refs = [weakref.ref(t) for t in (x, y, z)]
        torch.autograd.grad(z, (x, y), u)
        del x, y, z
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        summary = tracker.close()["summary"]
        self.assertEqual(summary["forward"], 1)
        self.assertEqual(summary["recompute"], 0)
        self.assertEqual(summary["backward"], 2)
        self.assertEqual(summary["deviations"]["dtype"], 1)
        self.assertFalse(summary["matches"])

    def test_early_checkpoint_stop_and_bypass(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        tracker = self.observe()
        x, y, u = self.data
        # The recomputation may stop as soon as the inputs are saved.
        z = checkpoint(self.layers[0]._combine_projections, x, y, use_reentrant=False)
        torch.autograd.grad(z, (x, y), u)
        with torch.no_grad():
            self.layers[1](x, y)
        row = tracker.close()
        stats = observer.validate(row, 8)
        self.assertFalse(stats["matches"])
        self.assertEqual(stats["forward"], 1)
        self.assertIn(stats["recompute"], (0, 1))
        self.assertEqual(stats["backward"], 2)
        self.assertEqual(stats["no_grad"], 1)
        self.assertEqual(stats["deviations"]["forward_visits"], 7)

    def test_remove_before_backward_and_partial_install(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        x, y, u = self.data
        tracker = self.observe()
        z = self.layers[0](x, y)
        tracker.remove()
        torch.autograd.grad(z, (x, y), u)
        self.assertEqual(tracker.close()["summary"]["backward"], 0)
        self.assertIsNone(_get_current_dispatch_mode())
        self.layers[-1]._outgoing = True
        with self.assertRaises(ValueError):
            observer.install(self.model, 8)
        for layer in self.layers:
            self.assertNotIn("_combine_projections", vars(layer))
