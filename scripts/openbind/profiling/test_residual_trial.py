"""Portable proof checks and CPU rehearsal with real PairBlock/dropout methods."""

import gc
import unittest
import weakref
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import residual_trial as trial


def example(recycles=1):
    """Synthetic valid proof. The gradient layout split is illustrative."""
    calls = 208 * (recycles + 2)
    return dict(
        version=1,
        crop=768,
        blocks=52,
        recycles=recycles,
        no_grad=208 * recycles,
        forward=208,
        recompute=208,
        backward=208,
        dense=156 * (recycles + 2),
        transposed=52 * (recycles + 2),
        verified_outputs=calls,
        verified_masks=208,
        verified_grads=416,
        rng_checks=calls,
        grad_dense=156,
        grad_transposed=52,
    )


class ProofTest(unittest.TestCase):
    def test_counts_and_types(self):
        for r in range(4):
            row = example(r)
            self.assertIs(trial.validate(row), row)
        for d in (0, 208):
            trial.validate(example() | dict(grad_dense=d, grad_transposed=208 - d))
        for key, value in example().items():
            for bad in (True, float(value), value - 1):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    trial.validate(example() | {key: bad})
        for row in (
            None,
            {},
            example(-1),
            example(4),
            example() | {"extra": 1},
            example() | dict(grad_dense=-1, grad_transposed=209),
            example() | dict(grad_dense=209, grad_transposed=-1),
        ):
            with self.assertRaises(ValueError):
                trial.validate(row)
        with self.assertRaises(ValueError):
            trial.validate(example() | {"crop": 8}, crop=8)


def build():
    import torch

    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.primitives.dropout import DropoutRowwise

    class Update(torch.nn.Module):
        def forward(self, x, **kwargs):
            return x.contiguous() * 0.00390625

    class Transition(torch.nn.Module):
        def forward(self, x, **kwargs):
            # Save after all four additions. Nonreentrant checkpoint stops
            # during this normalization, without returning from the block.
            return torch.nn.functional.layer_norm(x, (128,)) * 0.00390625

    def block():
        holder = torch.nn.Module()
        pair = PairBlock.__new__(PairBlock)
        torch.nn.Module.__init__(pair)
        holder.pair_stack = pair
        for name in trial._SITES:
            setattr(pair, name, Update())
        pair.pair_transition = Transition()
        pair.ps_dropout_row_layer = DropoutRowwise(0.25)
        return holder

    model = torch.nn.Module()
    model._turbo_backend = "turbo"
    pairs = []
    for name, size in (("msa_module", 4), ("pairformer_stack", 48)):
        stack = torch.nn.Module()
        setattr(model, name, stack)
        stack.blocks = torch.nn.ModuleList(block() for _ in range(size))
        pairs.extend(b.pair_stack for b in stack.blocks)
    model.unrelated = block()
    return model, pairs


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class Rehearsal(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.model, self.pairs = build()
        self.z = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16, requires_grad=True)
        self.mask = torch.ones(1, 8, 8, dtype=torch.bfloat16).tril()
        self.upstream = torch.randn_like(self.z)

    def attach(self):
        import torch

        tracker = trial._install(self.model, 8, torch.device("cpu"))
        self.addCleanup(tracker.remove)
        return tracker

    def restored(self):
        for pair in [*self.pairs, self.model.unrelated.pair_stack]:
            self.assertNotIn("tri_mul_out_in", vars(pair))
            self.assertNotIn("tri_att_start_end", vars(pair))
            self.assertFalse(pair.ps_dropout_row_layer.dropout._forward_hooks)

    def step(self, recycles=1, count=52, preserve=True):
        import torch
        from torch.utils.checkpoint import checkpoint

        z = self.z
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.no_grad():
                for _ in range(recycles):
                    for pair in self.pairs[:count]:
                        z = pair(z, self.mask)
            z = self.z + z.detach()
            for pair in self.pairs[:count]:
                z = checkpoint(
                    pair, z, self.mask, use_reentrant=False, preserve_rng_state=preserve
                )
        (grad,) = torch.autograd.grad(z, self.z, self.upstream)
        return z, grad, torch.get_rng_state()

    def test_real_dropout_replay_gradients_and_cleanup(self):
        import torch

        pair = self.pairs[0]
        calls, returns, refs = [], [], []

        def observe(layer, args, options, output):
            refs.append(weakref.ref(output))
            mask = options.pop("mask")
            calls.append((mask.stride(), args[0].stride(), options))

        self.enterContext(
            pair.tri_att_end.register_forward_hook(observe, with_kwargs=True)
        )
        self.enterContext(pair.register_forward_hook(lambda *args: returns.append(1)))
        before = torch.get_rng_state()
        native = self.step()
        original = calls.copy()
        self.assertEqual((len(calls), len(returns)), (3, 2))
        self.assertTrue(all(kw["transpose_bias"] for _, _, kw in calls))
        self.assertEqual(calls[0][0], self.mask.transpose(-1, -2).stride())
        calls.clear()
        returns.clear()
        torch.set_rng_state(before)
        tracker = self.attach()
        self.assertNotIn("tri_mul_out_in", vars(self.model.unrelated.pair_stack))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        result = self.step()
        trial._same(native[0], result[0], "output")
        trial._same(native[1], result[1], "input grad")
        self.assertTrue(torch.equal(native[2], result[2]))
        self.assertEqual(original, calls)
        self.assertEqual(len(returns), 2)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        row = tracker.close()
        self.assertEqual(row, example() | {"crop": 8})
        self.assertFalse(tracker.saved)
        self.restored()
        with self.assertRaises(ValueError):
            tracker.close()

    def test_three_recycles(self):
        tracker = self.attach()
        self.step(3)
        self.assertEqual(tracker.close(), example(3) | {"crop": 8})

    def test_wrong_rng_and_incomplete_coverage(self):
        tracker = self.attach()
        with self.assertRaisesRegex(ValueError, "replayed mask|RNG"):
            self.step(0, count=1, preserve=False)
        tracker.remove()
        self.restored()
        tracker = self.attach()
        self.step(0, count=51)
        with self.assertRaises(ValueError):
            tracker.close()
        self.restored()

    def test_installer_scoping_and_rejections(self):
        import torch

        pair = self.pairs[-1]
        row = pair.ps_dropout_row_layer
        with self.assertRaises(ValueError):
            trial.install(self.model, crop=8)
        with self.assertRaises(ValueError):
            trial._install(self.model, 768, torch.device("cpu"))
        for target, attr, wrong in (
            (self.model, "_turbo_backend", "native"),
            (self.model, "training", False),
            (self.model.msa_module, "blocks", torch.nn.ModuleList()),
            (pair, "tri_mul_out_in", lambda **kwargs: None),
            (type(pair), "tri_att_start_end", lambda **kwargs: None),
            (pair.tri_att_start, "training", False),
            (row, "batch_dim", [-2]),
            (row, "r", 0.1),
            (row.dropout, "p", 0.5),
            (row.dropout, "inplace", True),
            (row, "training", False),
            (row.dropout, "training", False),
        ):
            with (
                self.subTest(attr=attr),
                patch.object(target, attr, wrong),
                self.assertRaises(ValueError),
            ):
                self.attach()
            self.restored()
        with (
            row.register_forward_hook(lambda *args: None),
            self.assertRaises(ValueError),
        ):
            self.attach()
        self.restored()
        tracker = self.attach()
        with self.assertRaises(ValueError):
            self.attach()
        self.assertIn("tri_mul_out_in", vars(pair))
        tracker.remove()
        self.restored()

    def test_runtime_mode_and_layout(self):
        pair = self.pairs[0]
        tracker = self.attach()
        for z, options in (
            (self.z, {"inplace_safe": True}),
            (self.z, {"chunk_size": 4}),
            (self.z, {"use_deepspeed_evo_attention": True}),
            (self.z, {"use_cueq_triangle_kernels": True}),
            (self.z, {"use_triton_triangle_kernels": True}),
            (self.z, {"use_lma": True}),
            (self.z.float(), {}),
            (self.z.transpose(1, 2), {}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                pair(z, self.mask, **options)
        tracker.remove()
        self.restored()

    def test_candidate_corruption_aborts(self):
        import torch

        for fault in ("output", "rng", "gradient", "mutation"):
            tracker = self.attach()
            kernel = tracker.kernel

            def changed(x, update, mask, kernel=kernel, fault=fault):
                y = kernel(x, update, mask)
                if fault == "rng":
                    torch.rand(())
                elif fault == "output":
                    y.detach().view(torch.int16)[0, 0, 0, 0] ^= 1
                elif fault == "mutation":
                    x.detach().add_(0)
                else:

                    def corrupt(inputs, outputs):
                        return (inputs[0], -inputs[1], None)

                    y.grad_fn.register_hook(corrupt)
                return y

            tracker.kernel = changed
            with (
                self.subTest(fault=fault),
                self.assertRaisesRegex(ValueError, "output|RNG|gradient"),
            ):
                self.step(0, count=1)
            tracker.remove()
            self.restored()


if __name__ == "__main__":
    unittest.main()
