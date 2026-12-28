"""CPU-only ordered replay, cleanup, and per-word discrepancy checks."""

import json
import random
import subprocess
import sys
import unittest
import weakref
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_boundary as boundary
from scripts.openbind.profiling import rank_clock_reduce as reduce
from scripts.openbind.profiling import rank_clock_state as state
from scripts.openbind.profiling import test_rank_clock_boundary


def example(atoms=7):
    def counts():
        return dict(
            sum=0,
            count=0,
            mean=0,
            live=0,
            sum_runs=0,
            count_runs=0,
            mean_runs=0,
            live_runs=0,
        )

    return dict(
        version=1,
        step=6,
        calls=1,
        atoms=atoms,
        repeats=8,
        scatter_calls=32,
        fast=counts(),
        deterministic=counts(),
        between=dict(sum=0, count=0, mean=0),
    )


class ReceiptTests(unittest.TestCase):
    def test_portable(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import json,sys; "
                "from scripts.openbind.profiling import rank_clock_reduce as r;"
                "r.validate(json.load(sys.stdin));"
                "assert not {'torch','numpy','openfold3'}.intersection(sys.modules)",
            ],
            check=True,
            input=json.dumps(example()),
            text=True,
        )

    def test_checks(self):
        row = example()
        self.assertIs(reduce.validate(row), row)
        for change in (
            dict(step=7),
            dict(scatter_calls=31),
            dict(atoms=True),
            dict(atoms=0),
            dict(atoms=16385),
            dict(calls=2),
            dict(extra=0),
            dict(repeats=7),
            dict(version=True),
            dict(fast={}),
            dict(between=[]),
            dict(between=dict(sum=1, count=385, mean=0)),
            dict(between=dict(sum=1, count=0, mean=2)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reduce.validate(row | change)
        for mode in reduce.MODES:
            for change in (
                dict(sum=1),
                dict(count=-1),
                dict(sum=True),
                dict(count_runs=1),
                dict(sum_runs=8, sum=8),
                dict(mean=1, mean_runs=1),
                dict(sum_runs=1, sum=384**2 + 1),
                dict(live=1, live_runs=8),
                dict(live_runs=1, live=1),
                dict(extra=0),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    reduce.validate(row | {mode: row[mode] | change})


def fixture(torch, helper, fault=None):
    """Give the boundary fixture the actual two-scatter helper on fabricated data."""
    module, batch, seen = test_rank_clock_boundary.fixture(torch)
    embedder = module.model.input_embedder
    encoder = embedder.atom_attn_enc
    batch["atom_to_token_index"] = torch.tensor([[0, 1, 0, 0, 1, 2, 0]])
    batch["atom_mask"][0, -1] = 0

    def encode(*, batch):
        x = batch["x"]
        y = encoder.linear_q(x)
        if fault == "duplicate":
            encoder.linear_q(x)
        reduced = helper(
            batch["token_mask"],
            batch["atom_to_token_index"],
            batch["atom_mask"],
            y,
            -2,
            "mean",
        )
        if fault == "mutate":
            batch["atom_mask"].add_(0)
        seen["live"] = reduced
        return reduced, x, None, None

    def embed(x):
        y = encoder(batch=batch | {"x": x})[0]
        z = torch.cat((y, y[:, :, :65]), dim=-1)
        return z, None, None

    encoder.forward = encode
    embedder.forward = embed
    return module, batch, seen


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires CPU PyTorch")
class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from openfold3.core.utils import atomize_utils

        cls.torch = torch
        cls.helpers = atomize_utils

    def setup_fixture(self, fault=None):
        return fixture(self.torch, self.helpers.aggregate_atom_feat_to_tokens, fault)

    def clean(self, module):
        for layer in (*module.model.modules(), module.loss):
            self.assertFalse(layer._forward_pre_hooks)
            self.assertFalse(layer._forward_hooks)

    def test_live_forward_and_backward(self):
        torch = self.torch
        module, batch, seen = self.setup_fixture()
        calls = []
        views = []
        helper = self.helpers.aggregate_atom_feat_to_tokens

        def check(*args):
            self.assertIn("loss", seen)
            self.clean(module)
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertTrue(all(not x.requires_grad for x in args[:4]))
            calls.append(torch.are_deterministic_algorithms_enabled())
            views.append(weakref.ref(args[3]))
            return helper(*args)

        def run():
            loss = module.loss(*module.model(batch))[0]
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertIs(seen["loss"], loss)
            loss.backward()
            return [
                loss.detach(),
                batch["x"].grad,
                *(p.grad for p in module.model.parameters()),
            ]

        expected = run()
        module.model.zero_grad(set_to_none=True)
        batch["x"].grad = None
        seen.clear()
        rng = torch.get_rng_state()
        with (
            patch.object(self.helpers, "aggregate_atom_feat_to_tokens", check),
            boundary.observe(module, state) as base,
            reduce.observe(module) as probe,
        ):
            actual = run()
            self.clean(module)
            self.assertTrue(all(view() is None for view in views))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for x, y in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(x, y))
            with self.assertRaises(ValueError):
                probe.result()
            module.global_step = 6
            run()
        self.assertEqual(probe.result(), example())
        self.assertEqual(base.result()["encoder"]["nbytes"], 4 * 384**2)
        self.assertEqual(calls, [False] * 8 + [True] * 8)
        self.clean(module)

    def test_discrepancies_including_signed_zero(self):
        module, batch, _ = self.setup_fixture()
        sample = reduce._sample
        iteration = 0

        def shifted(*args):
            nonlocal iteration
            row = sample(*args)
            iteration += 1
            if iteration == 2 or iteration > 8:
                for key in ("sum", "mean"):
                    row[key][0, -1, 0] = -0.0
            return row

        with patch.object(reduce, "_sample", shifted), reduce.observe(module) as probe:
            module.loss(*module.model(batch))
        expected = example()
        expected["fast"].update(
            sum=1, mean=1, live=1, sum_runs=1, mean_runs=1, live_runs=1
        )
        expected["deterministic"].update(live=8, live_runs=8)
        expected["between"].update(sum=1, mean=1)
        self.assertEqual(probe.result(), expected)

    def test_detached_autocast_and_flags(self):
        torch = self.torch
        before = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, before, warn_only=warn)
        torch.use_deterministic_algorithms(False, warn_only=True)
        module, batch, _ = self.setup_fixture()
        sample = reduce._sample

        def replay(*args):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertFalse(torch.is_grad_enabled())
            return sample(*args)

        with patch.object(reduce, "_sample", replay), reduce.observe(module) as probe:
            pair = module.model(batch)
            with torch.autocast("cpu"):
                loss = module.loss(*pair)[0]
                self.assertTrue(torch.is_autocast_enabled("cpu"))
                self.assertTrue(torch.is_grad_enabled())
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            loss.backward()
        self.assertEqual(probe.result(), example())
        torch.use_deterministic_algorithms(True)
        with self.assertRaises(ValueError), reduce.observe(module):
            module.model(batch)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.clean(module)

    def test_restore_on_error(self):
        import numpy as np

        torch = self.torch
        for abort in (True, False):
            module, batch, _ = self.setup_fixture()
            helper = self.helpers.aggregate_atom_feat_to_tokens
            before = torch.get_rng_state()
            python = random.getstate()
            numpy = state.fingerprint(np.random.get_state())
            fill = torch.utils.deterministic.fill_uninitialized_memory

            def bad(*args, helper=helper, abort=abort, fill=fill):
                if torch.are_deterministic_algorithms_enabled():
                    random.random()
                    np.random.rand()
                    torch.rand(1)
                    if abort:
                        torch.utils.deterministic.fill_uninitialized_memory = not fill
                        raise RuntimeError("stop")
                return helper(*args)

            with (
                self.subTest(abort=abort),
                self.assertRaises(RuntimeError if abort else ValueError),
                patch.object(self.helpers, "aggregate_atom_feat_to_tokens", bad),
                reduce.observe(module) as probe,
            ):
                module.loss(*module.model(batch))
            self.clean(module)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            self.assertEqual(torch.utils.deterministic.fill_uninitialized_memory, fill)
            self.assertEqual(random.getstate(), python)
            self.assertEqual(state.fingerprint(np.random.get_state()), numpy)
            self.assertTrue(torch.equal(torch.get_rng_state(), before))
            with self.assertRaises(ValueError):
                probe.result()

    def test_bad_capture_or_replay(self):
        for fault in (
            "mutate",
            "duplicate",
            "step",
            "missing",
            "shape",
            "abort",
            "scatter",
        ):
            module, batch, _ = self.setup_fixture(fault)
            helper = self.helpers.aggregate_atom_feat_to_tokens
            if fault == "step":
                module.global_step += 1
            if fault == "shape":
                batch["atom_mask"] = self.torch.ones(1, 16385)
            if fault == "scatter":

                def helper(*args):
                    return self.torch.zeros(1, 384, 384)

            with (
                self.subTest(fault=fault),
                self.assertRaises(RuntimeError if fault == "abort" else ValueError),
                patch.object(self.helpers, "aggregate_atom_feat_to_tokens", helper),
                reduce.observe(module) as probe,
            ):
                output = module.model(batch)
                if fault == "abort":
                    raise RuntimeError("stop")
                if fault != "missing":
                    module.loss(*output)
            self.clean(module)
            with self.assertRaises(ValueError):
                probe.result()
