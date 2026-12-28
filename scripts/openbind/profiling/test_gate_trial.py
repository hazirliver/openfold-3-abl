"""Portable gate proofs plus small checkpointed CPU runs of the real modules.

The CPU harness replaces only the device/size restriction and two Triton
launches. It exercises the actual autograd function. CUDA arithmetic is
covered separately by the isolated H100 sweep.
"""

import gc
import unittest
import weakref
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import gate_trial as trial

HAS_RUNTIME = find_spec("torch") and find_spec("triton")


def example(recycles=1):
    calls = 52 * (recycles + 2)
    return dict(
        version=1,
        crop=768,
        blocks=52,
        recycles=recycles,
        no_grad=52 * recycles,
        forward=52,
        recompute=52,
        backward=52,
        fused_calls=calls,
        grad_dense=52,
        verified_outputs=calls,
        verified_grads=104,
        rng_checks=calls + 52,
    )


class Receipt(unittest.TestCase):
    def test_schema(self):
        for r in range(4):
            proof = example(r)
            self.assertIs(trial.validate(proof), proof)
        for k, v in example().items():
            for invalid in (True, float(v), v - 1):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    trial.validate(example() | {k: invalid})
        for row in (None, {}, example(-1), example(4), example() | {"extra": 0}):
            with self.assertRaises(ValueError):
                trial.validate(row)
        with self.assertRaises(ValueError):
            trial.validate(example() | {"crop": 3}, crop=3)


class _Launch:
    def __init__(self, fixture, backward):
        self.f = fixture
        self.backward = backward

    def __getitem__(self, grid):
        import torch

        def launch(a, b, *args, **options):
            f = self.f
            f.assertEqual(grid, (5,))
            f.assertEqual(args[-2:], (4608, 1024))
            f.assertEqual(options, f.op._OPTIONS)
            f.assertFalse(torch.is_grad_enabled())
            silu = torch.nn.functional.silu(a)
            if self.backward:
                f.calls["backward"] += 1
                dy, da, db = args[:3]
                da.copy_(torch.ops.aten.silu_backward.default(dy * b, a))
                db.copy_(dy * silu)
                if f.fault == "da":
                    da.view(torch.int16).flatten()[0].bitwise_xor_(1)
                elif f.fault == "db":
                    db.view(torch.int16).flatten()[0].bitwise_xor_(1)
                elif f.fault == "dy":
                    dy.add_(0)
                elif f.fault == "backward_rng":
                    torch.rand(1)
            else:
                f.calls["forward"] += 1
                y = args[0]
                y.copy_(silu * b)
                if f.fault == "y":
                    y.view(torch.int16).flatten()[0].bitwise_xor_(1)
                elif f.fault == "a":
                    a.mul_(1)
                elif f.fault == "rng":
                    torch.rand(1)

        return launch


class Harness:
    def setUp(self):
        import torch

        from openfold3.core.model.primitives.activations import SwiGLU
        from scripts.openbind.profiling import gate_bf16

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(31)
        self.model = torch.nn.Module()
        self.model._turbo_backend = "turbo"
        self.layers = []
        for name, n in (("msa_module", 4), ("pairformer_stack", 48)):
            stack = torch.nn.Module()
            self.model.add_module(name, stack)
            stack.blocks = torch.nn.ModuleList()
            for _ in range(n):
                block = torch.nn.Module()
                block.pair_stack = torch.nn.Module()
                transition = block.pair_stack.pair_transition = torch.nn.Module()
                transition.swiglu = SwiGLU(128, 512)
                self.layers.append(transition.swiglu)
                stack.blocks.append(block)
        self.model.unrelated = SwiGLU(128, 512)
        self.out = torch.nn.Linear(512, 128, bias=False)
        self.x = torch.randn(1, 3, 3, 128, requires_grad=True)
        self.dy = torch.randn_like(self.x, dtype=torch.bfloat16)
        self.calls = Counter()
        self.fault = None
        self.op = gate_bf16
        # A Mock would hold every projected tensor in its call history.
        self.enterContext(patch.object(gate_bf16, "_device", lambda t: None))
        self.enterContext(patch.object(gate_bf16, "_forward", _Launch(self, False)))
        self.enterContext(patch.object(gate_bf16, "_backward", _Launch(self, True)))

        def small(a, b):
            gate_bf16._dense(a, b)
            return gate_bf16._Gate.apply(a, b)

        self.enterContext(patch.object(gate_bf16, "gate_bf16", small))

    def attach(self):
        import torch

        scope = trial._install(self.model, 3, torch.device("cpu"), self.scope, self.op)
        self.addCleanup(scope.remove)
        return scope

    def restored(self):
        for layer in [*self.layers, self.model.unrelated]:
            self.assertNotIn("forward", vars(layer))

    def transition(self, x, layer):
        import torch

        return self.out(layer(torch.nn.functional.dropout(x, p=0.125)))

    def step(self, count=52, recycles=1, preserve=True):
        import torch
        from torch.utils.checkpoint import checkpoint

        layers = self.layers[:count]
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            for _ in range(recycles):
                for layer in layers:
                    self.transition(self.x, layer)
        with torch.autocast("cpu", torch.bfloat16):
            ys = [
                checkpoint(
                    self.transition,
                    self.x,
                    layer,
                    use_reentrant=False,
                    preserve_rng_state=preserve,
                )
                for layer in layers
            ]
        params = (
            self.x,
            self.out.weight,
            *(p for layer in layers for p in layer.parameters()),
        )
        grads = torch.autograd.grad(ys, params, [self.dy] * count)
        return [t.detach() for t in (*ys, *grads)], torch.get_rng_state()

    def parity(self, proof, recycles):
        import torch

        events = []
        for name in ("linear_a", "linear_b"):
            child = getattr(self.layers[0], name)

            def call(layer, args, output, name=name):
                self.assertTrue(torch.is_autocast_enabled("cpu"))
                self.assertEqual(output.dtype, torch.bfloat16)
                events.append(name)

            self.enterContext(child.register_forward_hook(call))
        before = torch.get_rng_state()
        native, rng = self.step(recycles=recycles)
        order = events.copy()
        self.assertEqual(order, ["linear_a", "linear_b"] * (2 + recycles))
        events.clear()
        torch.set_rng_state(before)
        tracker = self.attach()
        self.assertNotIn("forward", vars(self.model.unrelated))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        outputs, current = self.step(recycles=recycles)
        self.assertEqual(events, order)
        self.assertEqual(tracker.close(), proof(recycles) | {"crop": 3})
        self.assertEqual(self.calls, dict(forward=52 * (recycles + 2), backward=52))
        self.restored()
        self.assertTrue(torch.equal(rng, current))
        for x, y in zip(native, outputs, strict=True):
            self.assertEqual((x.dtype, x.stride()), (y.dtype, y.stride()))
            self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))
        with self.assertRaises(ValueError):
            tracker.close()

    def check_release(self):
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef
        from torch.utils.checkpoint import checkpoint

        tracker = self.attach()
        refs, stores = [], []

        def observe(module, args, output):
            refs.append(weakref.ref(output))
            stores.append(StorageWeakRef(output.untyped_storage()))

        gate = self.layers[0]
        for proj in (gate.linear_a, gate.linear_b):
            self.enterContext(proj.register_forward_hook(observe))
        with torch.autocast("cpu", torch.bfloat16):
            y = checkpoint(self.transition, self.x, gate, use_reentrant=False)
        gc.collect()
        self.assertEqual(len(refs), 2)
        self.assertTrue(all(r() is None for r in refs))
        self.assertTrue(all(s.expired() for s in stores))
        torch.autograd.grad(y, self.x, self.dy)
        del y
        gc.collect()
        self.assertEqual(len(stores), 4)
        self.assertTrue(all(s.expired() for s in stores))
        with self.assertRaises(ValueError):
            tracker.close()
        self.restored()


@unittest.skipUnless(HAS_RUNTIME, "Requires local PyTorch and Triton")
class Diagnostic(Harness, unittest.TestCase):
    scope = trial._Trial

    def test_full_shadow(self):
        self.parity(example, 2)

    def test_no_activations_held(self):
        self.check_release()

    def test_corrupt_results_and_replay(self):
        for fault, reason in (
            ("y", "product bits"),
            ("a", "projection mutation"),
            ("rng", "RNG"),
            ("da", "first gradient bits"),
            ("db", "second gradient bits"),
            ("dy", "backward mutation"),
            ("backward_rng", "RNG"),
            ("replay", "RNG"),
        ):
            with self.subTest(fault=fault):
                self.fault = fault
                tracker = self.attach()
                with self.assertRaisesRegex(ValueError, reason):
                    self.step(count=1, recycles=0, preserve=fault != "replay")
                tracker.remove()
                self.restored()

    def test_guards_and_cleanup(self):
        import torch

        with self.assertRaises(ValueError):
            trial.install(self.model, crop=3)
        for hook in (
            self.layers[-1].swish.register_forward_hook,
            self.layers[-1].swish.register_forward_pre_hook,
            self.layers[-1].swish.register_full_backward_hook,
            torch.nn.modules.module.register_module_forward_hook,
        ):
            with hook(lambda *args: None), self.assertRaises(ValueError):
                self.attach()
            self.restored()
        tracker = self.attach()
        with self.assertRaises(ValueError):
            self.attach()
        with self.assertRaisesRegex(ValueError, "alternate route"):
            self.layers[0](self.x, use_kernel=True)
        with self.assertRaisesRegex(ValueError, "dense BF16"):
            self.layers[0](self.x)
        tracker.remove()
        self.restored()

    def test_reject_projection_alias_and_stride(self):
        import torch

        for mode in ("alias", "transpose"):
            gate = self.layers[0]
            tracker = self.attach()
            saved = []

            def redirect(layer, args, output, mode=mode, saved=saved):
                return saved[0] if mode == "alias" else output.transpose(1, 2)

            with (
                torch.autocast("cpu", torch.bfloat16),
                gate.linear_a.register_forward_hook(
                    lambda m, a, x, s=saved: s.append(x)
                ),
                gate.linear_b.register_forward_hook(redirect),
                self.assertRaises(ValueError),
            ):
                gate(self.x)
            tracker.remove()
            self.restored()


if __name__ == "__main__":
    unittest.main()
