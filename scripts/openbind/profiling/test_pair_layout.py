"""CPU coverage of the first-batch pair layout observer."""

import importlib.util
import json
import random
import unittest
from unittest.mock import patch

from scripts.openbind.profiling.pair_layout import install, validate

if importlib.util.find_spec("torch") is not None:
    import numpy as np
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import checkpoint

    from openfold3.core.model.latent import base_blocks, msa_module, pairformer
    from openfold3.core.model.primitives import LayerNorm
    from scripts.openbind.profiling.test_pair_norm_dispatch import block, candidate
else:
    torch = None


def small_model(module):
    """Use the actual stack constructors with tiny hidden dimensions."""
    common = dict(
        c_z=128,
        c_hidden_mul=8,
        c_hidden_pair_att=4,
        no_heads_pair=2,
        no_blocks=1,
        transition_type="swiglu",
        transition_n=1,
        pair_dropout=0.25,
        fuse_projection_weights=False,
        blocks_per_ckpt=1,
        inf=1e8,
    )

    def stack():
        return pairformer.PairFormerStack(
            c_s=8, c_hidden_pair_bias=4, no_heads_pair_bias=2, **common
        )

    model = torch.nn.Module()
    with (
        patch.object(base_blocks, "PairBlock", module.PairBlock),
        patch.object(pairformer, "PairBlock", module.PairBlock),
    ):
        model.msa_module = msa_module.MSAModuleStack(
            c_m=8,
            c_hidden_msa_att=4,
            c_hidden_opm=4,
            no_heads_msa=2,
            msa_dropout=0.1,
            opm_first=True,
            eps=1e-8,
            **common,
        )
        model.pairformer_stack = stack()
        model.aux_heads = torch.nn.Module()
        model.aux_heads.pairformer_embedding = torch.nn.Module()
        model.aux_heads.pairformer_embedding.pairformer_stack = stack()
    return model


@unittest.skipIf(torch is None, "Requires the OF3 training environment")
class PairLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = candidate()

    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.model = small_model(self.module)
        self.pairs = [
            stack.blocks[0].pair_stack
            for stack in (
                self.model.msa_module,
                self.model.pairformer_stack,
                self.model.aux_heads.pairformer_embedding.pairformer_stack,
            )
        ]
        # Replace the inner attention provider, retaining the real transposes,
        # norms, rowwise dropout, updates and residuals on CPU.
        for pair in self.pairs:
            for layer in (pair.tri_att_start, pair.tri_att_end):
                self.enterContext(
                    patch.object(layer.mha, "forward", lambda q_x, **kw: q_x)
                )
        self.z = torch.randn(1, 8, 8, 128, requires_grad=True)
        self.mask = torch.ones(1, 8, 8)

    def observe(self):
        tracker = install(self.model)
        self.addCleanup(tracker.remove)
        return tracker

    def test_live_boundaries_and_early_stop(self):
        tracker = self.observe()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            self.pairs[0](self.z.bfloat16(), self.mask.bfloat16())
        for pair in self.pairs:
            y = checkpoint(pair, self.z, self.mask, use_reentrant=False)
            y.sum().backward()
        receipt = json.loads(json.dumps(tracker.close()))
        self.assertEqual(receipt["blocks"], dict(msa=1, trunk=1, confidence=1))
        self.assertEqual(validate(receipt, 8), 3 * (1 + 3 * 2))
        rows = {
            (r["site"], r["edge"], r["grad_enabled"]): r
            for r in receipt["records"]
            if r["family"] == "msa"
        }
        self.assertEqual(len(rows), 2 * (5 * 2 + 3 * 2 + 1))
        self.assertEqual(rows["tri_att_end", "in", 1]["count"], 2)
        self.assertEqual(rows["pair_block", "out", 1]["count"], 1)
        for grad, dtype in enumerate(("bfloat16", "float32")):
            before = rows["tri_att_end.layer_norm", "in", grad]
            after = rows["tri_att_end.layer_norm", "out", grad]
            self.assertEqual(before["dtype"], dtype)
            self.assertEqual(after["dtype"], dtype)
            self.assertEqual(before["stride"], [8192, 128, 1024, 1])
            self.assertEqual(after["stride"], [8192, 1024, 128, 1])

    def test_no_added_ops_rng_or_grad_changes(self):
        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                calls.append(func)
                return func(*args, **(kwargs or {}))

        def run():
            calls.clear()
            with Trace():
                y = self.pairs[1](self.z, self.mask)
                (dx,) = torch.autograd.grad(y.sum(), self.z)
            return list(calls), torch.get_rng_state(), y, dx

        calls = []
        seed = torch.get_rng_state()
        expected = run()
        torch.set_rng_state(seed)
        tracker = self.observe()
        actual = run()
        self.assertEqual(actual[0], expected[0])
        for a, b in zip(actual[1:], expected[1:], strict=True):
            self.assertTrue(torch.equal(a, b))
        receipt = tracker.close()
        self.pairs[1](self.z, self.mask)
        self.assertEqual(receipt, tracker.close())

    def test_scope_and_partial_install_cleanup(self):
        model = self.model
        model.template_embedder = block(self.module, 64)
        model.unrelated = block(self.module)
        narrow = torch.nn.Module()
        narrow.pair_stack = block(self.module, 64)
        model.msa_module.blocks.append(narrow)
        existing = self.pairs[0].tri_att_start.register_forward_pre_hook(
            lambda *args: None, with_kwargs=True
        )
        self.addCleanup(existing.remove)

        def hooks():
            return [
                (tuple(m._forward_pre_hooks), tuple(m._forward_hooks))
                for m in model.modules()
            ]

        prior = hooks()
        with (
            patch.object(self.pairs[-1].pair_transition, "layer_norm", LayerNorm(128)),
            self.assertRaises(ValueError),
        ):
            install(model)
        self.assertEqual(hooks(), prior)
        tracker = self.observe()
        self.assertFalse(model.template_embedder.tri_mul_in._forward_hooks)
        self.assertFalse(model.unrelated.tri_mul_in._forward_hooks)
        self.assertFalse(narrow.pair_stack.tri_mul_in._forward_hooks)
        tracker.remove()
        self.assertEqual(hooks(), prior)

    def test_bad_histograms(self):
        tracker = self.observe()
        for pair in self.pairs:
            pair(self.z, self.mask)
        receipt = tracker.close()
        self.assertEqual(validate(receipt, 8), 9)
        with self.assertRaises(ValueError):
            validate(None, 8)
        with self.assertRaises(ValueError):
            validate(receipt, 7)
        rows = receipt["records"]
        for bad in (rows[1:], rows + [rows[0]], []):
            with self.assertRaises(ValueError):
                validate(dict(receipt, records=bad), 8)
        for bad in (
            dict(data=42),
            dict(family="other"),
            dict(site="tri_mul_in.layer_norm_in"),
            dict(stride=[1]),
            dict(dtype="int32"),
            dict(grad_enabled=2),
            dict(count=0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(dict(receipt, records=[rows[0] | bad, *rows[1:]]), 8)
