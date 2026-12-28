"""Portable gate receipts plus small synthetic checkpoint and scope checks."""

import gc
import json
import unittest
import weakref
from importlib.util import find_spec

from scripts.openbind.profiling import gate_observer as gate


def example(crop=768, recycles=1):
    """One matching anonymous CUDA receipt without PyTorch or a trace."""

    def layout(width, dtype):
        return dict(
            shape=[1, crop, crop, width],
            stride=[crop * crop * width, crop * width, width, 1],
            dtype=dtype,
            device="cuda",
            offset=0,
            full=True,
            aligned16=True,
        )

    def slot(n):
        return [1, n]

    visits = []
    for i, phase in enumerate(["no_grad"] * recycles + ["forward", "recompute"]):
        a, s, b, y = [slot(i * 4 + j) for j in range(1, 5)]
        visits.append(
            dict(
                phase=phase,
                input=[0, 0],
                outputs=[y],
                calls=[["silu", a, s], ["mul", s, b, y]],
            )
        )
    dy, db, ds, da = [slot((recycles + 2) * 4 + j) for j in range(1, 5)]
    visits.append(
        dict(
            phase="mul_grad",
            input=dy,
            outputs=[ds, db],
            calls=[["mul", dy, s, db], ["mul", dy, b, ds]],
        )
    )
    visits.append(
        dict(
            phase="silu_grad",
            input=ds,
            outputs=[da],
            calls=[["silu_backward", ds, a, da]],
        )
    )
    chain = dict(silu=52, mul=52, silu_backward=0)
    summary = dict(
        sites=52,
        matched_sites=52,
        matches=True,
        recycles=recycles,
        device="cuda",
        no_grad=52 * recycles,
        forward=52,
        recompute=52,
        backward=52,
        operations=dict(
            no_grad={k: n * recycles for k, n in chain.items()},
            forward=chain,
            recompute=chain,
            backward=dict(silu=0, mul=104, silu_backward=52),
        ),
        deviations={},
    )
    row = dict(
        version=1,
        crop=crop,
        layouts=[layout(128, "float32"), layout(512, "bfloat16")],
        sites=[visits] * 52,
        summary=summary,
    )
    return json.loads(json.dumps(row))


class TestReceipt(unittest.TestCase):
    def test_portable(self):
        for n in range(4):
            row = example(recycles=n)
            self.assertTrue(gate.validate(row)["matches"])
            self.assertEqual(row["summary"]["operations"]["no_grad"]["silu"], 52 * n)

    def test_reject_malformed_receipts(self):
        for path, value in (
            (("version",), True),
            (("crop",), 384),
            (("private",), "extra"),
            (("layouts", 1, "dtype"), "private"),
            (("layouts", 0, "stride"), [1, -1, 0, 0]),
            (("layouts", 1, "device"), "private"),
            (("layouts", 1, "offset"), True),
            (("layouts", 1, "aligned16"), 1),
            (("sites", 2, 0, "phase"), "private"),
            (("sites", 0, 0, "calls", 0, 0), "wrong"),
            (("sites", 0, 0, "calls", 0, 1), [False, 9]),
            (("sites", 0, 0, "calls", 0, 1), [0, 9999999]),
            (("summary", "operations", "backward", "mul"), 104.0),
            (("summary", "matches"), 1),
            (("summary", "recycles"), True),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    gate.validate(row)

    def test_counterexamples(self):
        for path, value, reason in (
            (("layouts", 1, "stride"), [1, 768, 768, 1], "stride"),
            (("layouts", 1, "dtype"), "float32", "dtype"),
            (("layouts", 1, "full"), False, "full"),
            (("sites", 2, 3, "calls", 0, 2), [1, 11], "product_gradient"),
            (("sites", 3, 4, "calls", 0, 2), [1, 5], "saved_input"),
            (("sites", 1, 2, "calls", 1, 1), [1, 11], "product_lineage"),
            (("sites", 3, 3, "input"), [1, 9], "alias"),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    gate.validate(row)
                row["summary"] = gate.assess(row["sites"], row["layouts"], 768)
                stats = gate.validate(row)
                self.assertFalse(stats["matches"])
                self.assertIn(reason, stats["deviations"])


def build():
    import torch
    from torch import nn

    class Product(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(128, 512, bias=False)
            self.b = nn.Linear(128, 512, bias=False)
            self.swish = nn.SiLU()
            self.variant = None

        def forward(self, x):
            a = self.a(x)
            s = self.swish(a)
            if self.variant == "abort":
                raise RuntimeError("synthetic abort")
            b = a if self.variant == "alias" else self.b(x)
            if self.variant == "transpose":
                b = b.transpose(-2, -3)
            if self.variant == "skip":
                return torch.relu(a)
            return s * b

    root = nn.Module()
    layers = []
    for path, count in gate.STACKS:
        stack = nn.Module()
        root.add_module(path, stack)
        stack.blocks = nn.ModuleList()
        for _ in range(count):
            block = nn.Module()
            block.pair_stack = nn.Module()
            transition = block.pair_stack.pair_transition = nn.Module()
            layer = transition.swiglu = Product()
            layers.append(layer)
            stack.blocks.append(block)
    root.unrelated = Product()
    return root, layers


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class TestObservation(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(137)
        self.model, self.layers = build()
        self.out = torch.nn.Linear(512, 128, bias=False)
        self.x = torch.randn(1, 3, 3, 128, requires_grad=True)
        self.grad = torch.randn_like(self.x, dtype=torch.bfloat16)

    def install(self):
        tracker = gate.install(self.model, crop=3)
        self.addCleanup(tracker.remove)
        return tracker

    def run_step(self, layers):
        import torch
        from torch.utils.checkpoint import checkpoint

        def transition(x, layer):
            return self.out(layer(x))

        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            for layer in layers:
                transition(self.x, layer)
        with torch.autocast("cpu", torch.bfloat16):
            result = [
                checkpoint(transition, self.x, layer, use_reentrant=False)
                for layer in layers
            ]
        parameters = (self.x, *layers[0].parameters(), self.out.weight)
        grads = torch.autograd.grad(result, parameters, [self.grad] * len(layers))
        return [t.detach() for t in (*result, *grads)]

    def test_exact_parity_and_coverage(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        before = torch.get_rng_state()
        layers = [*self.layers, self.model.unrelated]
        stock = self.run_step(layers)
        tracker = self.install()
        observed = self.run_step(layers)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for a, b in zip(stock, observed, strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(a.stride(), b.stride())
        row = tracker.close()
        self.assertEqual(row, tracker.close())
        expected = example(3)
        expected["summary"]["device"] = "cpu"
        self.assertEqual(gate.validate(row, 3), expected["summary"])
        self.assertEqual(len(row["layouts"]), 2)
        self.assertTrue(all(layout["device"] == "cpu" for layout in row["layouts"]))
        self.assertIsNone(_get_current_dispatch_mode())
        for layer in layers:
            self.assertNotIn("forward", vars(layer))

    def test_deviations_are_observed(self):
        tracker = self.install()
        self.layers[2].variant = "alias"
        self.layers[3].variant = "transpose"
        self.layers[4].variant = "skip"
        self.run_step(self.layers[:5])
        stats = gate.validate(tracker.close(), 3)
        self.assertFalse(stats["matches"])
        self.assertEqual(stats["matched_sites"], 2)
        self.assertEqual(stats["deviations"]["alias"], 1)
        self.assertEqual(stats["deviations"]["stride"], 1)
        self.assertEqual(stats["deviations"]["forward_visits"], 47)
        self.assertEqual(stats["deviations"]["forward_chain"], 1)
        self.assertEqual(stats["deviations"]["mul_grad_visits"], 48)

    def test_nested_early_stop(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        from torch.utils.checkpoint import checkpoint

        tracker = self.install()
        with torch.autocast("cpu", torch.bfloat16):
            y = checkpoint(self.layers[0], self.x, use_reentrant=False)
        torch.autograd.grad(y, self.x, torch.randn_like(y).transpose(1, 2))
        row = tracker.close()
        stats = gate.validate(row, 3)
        ops = stats["operations"]
        self.assertEqual(ops["backward"], dict(silu=0, mul=2, silu_backward=1))
        self.assertEqual(ops["recompute"]["silu"], 1)
        self.assertIn(ops["recompute"]["mul"], (0, 1))
        self.assertIn("stride", stats["deviations"])
        self.assertIsNone(_get_current_dispatch_mode())

    def test_release_and_cleanup(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        tracker = self.install()
        with self.assertRaises(ValueError):
            gate.install(self.model, crop=3)
        x = torch.randn_like(self.x, requires_grad=True)
        output = self.layers[0](x)
        refs = [weakref.ref(t) for t in (x, output)]
        torch.autograd.grad(output, x, torch.randn_like(output))
        del x, output
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.layers[1].variant = "abort"
        with self.assertRaisesRegex(RuntimeError, "synthetic abort"):
            self.layers[1](self.x)
        tracker.remove()
        self.assertIsNone(_get_current_dispatch_mode())
        for layer in self.layers:
            self.assertNotIn("forward", vars(layer))
        self.model.pairformer_stack.blocks[
            -1
        ].pair_stack.pair_transition.swiglu = self.layers[0]
        with self.assertRaises(ValueError):
            gate.install(self.model, crop=3)
        for layer in self.layers:
            self.assertNotIn("forward", vars(layer))


if __name__ == "__main__":
    unittest.main()
