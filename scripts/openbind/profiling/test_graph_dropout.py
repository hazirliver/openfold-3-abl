"""Detached CPU rehearsal of stock and pre-staged synthetic row dropout."""

import subprocess
import sys
import unittest
import warnings
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_pair_groups as stock
from scripts.openbind.profiling import graph_dropout as probe


class Import(unittest.TestCase):
    def test_validator_environment(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import sys; from scripts.openbind.profiling import graph_dropout; "
                "assert 'torch' not in sys.modules",
            ],
            cwd=Path(probe.__file__).resolve().parents[3],
            check=True,
            timeout=15,
        )


@unittest.skipUnless(find_spec("torch"), "Requires OF3 test environment")
class Synthetic(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message="CUDA is not available.*")
        torch.random.default_generator.manual_seed(42)
        self.t = torch
        self.stack = stock.build(False)
        self.data, self.upstream = stock.draw(False, 101, 1)
        self.params = tuple(self.stack.parameters())
        self.sites = tuple(
            block.pair_stack.ps_dropout_row_layer.dropout for block in self.stack.blocks
        )

    def assert_clean(self):
        self.assertNotIn("forward", vars(self.stack))
        for site in self.sites:
            self.assertNotIn("forward", vars(site))
            self.assertFalse(site._forward_pre_hooks or site._forward_hooks)

    def test_exact_two_draws(self):
        t = self.t
        initial = t.get_rng_state()
        plan = probe.prepare(self.stack, self.data)
        self.assertTrue(t.equal(initial, t.get_rng_state()))
        self.assertIsNone(self.stack.blocks_per_ckpt)
        self.assert_clean()
        pointers = [x.data_ptr() for x in plan.buffers]
        self.assertEqual(len(set(pointers)), 16)
        first = None
        rng, equal = t.get_rng_state, t.equal
        for seed in (101, 102):
            data, upstream = stock.draw(False, seed, seed - 100)
            seen = []

            def capture(module, args, y, seen=seen):
                seen.append(y.detach().clone())

            with ExitStack() as hooks:
                for site in self.sites:
                    hooks.callback(site.register_forward_hook(capture).remove)
                reference, (state,), _ = stock.inspected(
                    self.stack, data, upstream, self.params, "1", seed
                )
            self.assertEqual(len(seen), 32)
            t.random.default_generator.manual_seed(seed)
            plan.stage()
            self.assertTrue(t.equal(state, rng()))
            self.assertEqual(pointers, [x.data_ptr() for x in plan.buffers])
            for mask, want in zip(plan.buffers, seen[:16], strict=True):
                self.assertTrue(t.equal(mask, want))
            if first is None:
                first = plan.buffers[0].clone()
            else:
                self.assertFalse(t.equal(first, plan.buffers[0]))
            flags = []
            original = t.utils.checkpoint.checkpoint

            def checked(fn, *args, flags=flags, original=original, **kw):
                flags.append(kw)
                return original(fn, *args, **kw)

            with (
                ExitStack() as guards,
                patch.object(t.utils.checkpoint, "checkpoint", checked),
                plan.override() as counts,
            ):
                # Use the reference to the original getter for test-only observations.
                for mod, attr in (
                    (t, "get_rng_state"),
                    (t, "set_rng_state"),
                    (t.cuda, "get_rng_state"),
                    (t.cuda, "set_rng_state"),
                    (t.cuda, "synchronize"),
                    (t, "equal"),
                ):
                    guards.enter_context(
                        patch.object(mod, attr, side_effect=AssertionError)
                    )
                outputs = stock.forward(self.stack, data, "1")
                self.assertTrue(equal(state, rng()))
                grads = t.autograd.grad(outputs, (*data[:2], *self.params), upstream)
                self.assertTrue(equal(state, rng()))
            self.assertEqual(
                flags, [dict(use_reentrant=False, preserve_rng_state=False)] * 4
            )
            self.assertEqual(counts, dict(blocks=4, forward=16, recompute=16))
            self.assert_clean()
            self.assertEqual(len(grads), 230)
            for comparison in stock.compare(reference, (*outputs, *grads)).values():
                self.assertEqual(comparison, dict(different=0, max_relative_l2=0.0))

    def test_survey_guard(self):
        t = self.t
        initial = t.get_rng_state()
        row = self.stack.blocks[1].pair_stack.ps_dropout_row_layer
        for item, key, bad in (
            (self.stack, "use_reentrant", True),
            (row, "dropout", self.sites[0]),
            (row, "batch_dim", [-2]),
            (row.dropout, "p", 0.3),
            (row.dropout, "inplace", True),
            (row.dropout, "training", False),
        ):
            with (
                self.subTest(key=key),
                patch.object(item, key, bad),
                self.assertRaises(ValueError),
            ):
                probe.prepare(self.stack, self.data)
            self.assert_clean()
        make = t.Tensor.new_ones

        def bad_ones(x, shape, *args, **kwargs):
            y = make(x, shape, *args, **kwargs)
            if tuple(y.shape) == (1, 1, 8, 4):
                y.zero_()
            return y

        with (
            patch.object(t.Tensor, "new_ones", bad_ones),
            self.assertRaises(ValueError),
        ):
            probe.prepare(self.stack, self.data)
        self.assertTrue(t.equal(initial, t.get_rng_state()))
        self.assert_clean()

    def test_scope_guard(self):
        plan = probe.prepare(self.stack, self.data)
        with self.assertRaises(ValueError), plan.override():
            self.fail("unstaged forward")
        plan.stage()
        with self.assertRaises(ValueError), plan.override():
            stock.forward(self.stack, self.data, "1")
        self.assert_clean()
        plan.stage()
        with self.assertRaises(ValueError), plan.override():
            stock.forward(self.stack, self.data, "2")
        plan.stage()
        with self.assertRaises(ValueError), plan.override():
            plan.stage()
        self.assert_clean()
        plan.stage()
        with self.assertRaises(RuntimeError), plan.override():
            raise RuntimeError("abort")
        self.assert_clean()
        row = self.stack.blocks[0].pair_stack.ps_dropout_row_layer
        with (
            patch.object(row, "dropout", self.t.nn.Dropout(0.25)),
            self.assertRaises(ValueError),
        ):
            plan.stage()
        rng = self.t.get_rng_state()
        plan.templates[-1].zero_()
        with self.assertRaises(ValueError):
            plan.stage()
        self.assertTrue(self.t.equal(rng, self.t.get_rng_state()))

    def test_reverse_order_and_early_stop(self):
        plan = probe.prepare(self.stack, self.data)
        plan.stage()
        cycle = probe._Cycle(plan)
        x = self.t.ones(1, 1, 8, 4)

        def draw(i, n):
            for j in range(n):
                self.assertIs(cycle.mask(i, x), plan.buffers[4 * i + j])

        for i in range(4):
            cycle.visit(i, draw, i, 4)
        with self.assertRaises(ValueError):
            cycle.visit(2, draw, 2, 4)
        for i in reversed(range(4)):
            cycle.visit(i, draw, i, 3 + i % 2)
        self.assertEqual(cycle.finish(), dict(blocks=4, forward=16, recompute=14))
        for slot, n in ((0, 3), (4, 2), (6, 5)):
            entries = cycle.calls.copy()
            entries[slot] = n
            with patch.object(cycle, "calls", entries), self.assertRaises(ValueError):
                cycle.finish()
        cycle = probe._Cycle(plan)
        with self.assertRaises(ValueError):
            cycle.visit(0, draw, 1, 4)
        cycle = probe._Cycle(plan)
        with self.assertRaises(ValueError):
            cycle.visit(0, cycle.mask, 0, x.to(self.t.bfloat16))
