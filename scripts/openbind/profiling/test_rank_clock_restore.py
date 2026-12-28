"""Synthetic CPU checks for the private restore guard."""

import os
import tempfile
import unittest
import weakref
from contextlib import contextmanager
from importlib.util import find_spec
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_restore as restore


@unittest.skipUnless(find_spec("torch"), "needs torch on CPU")
class RestoreTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.left = torch.nn.Linear(2, 2, bias=False)
                self.alias = self.left
                self.offset = torch.nn.Parameter(torch.zeros(2))
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return self.left(x) + self.offset

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.model = Model()
            self.model.left.weight.zero_()
        self.module = torch.nn.Module()
        self.module.model = self.model
        self.module.register_buffer("other", torch.zeros(1))
        self.refs = [weakref.ref(p) for p in self.model.parameters()]
        self.state = {
            k: torch.ones_like(v) for k, v in self.module.state_dict().items()
        }
        self.x = torch.ones(2)

    @contextmanager
    def guarded(self):
        module, model = self.module, self.model
        methods = module.load_state_dict, model.forward
        hooks = [m._load_state_dict_pre_hooks.copy() for m in module.modules()]
        before = model._forward_pre_hooks.copy()
        try:
            with restore.guard(module, self.refs) as check:
                with self.assertRaises(ValueError):
                    check.result()
                yield check
        finally:
            self.assertEqual((module.load_state_dict, model.forward), methods)
            self.assertEqual(model._forward_pre_hooks, before)
            self.assertEqual(
                [m._load_state_dict_pre_hooks for m in module.modules()], hooks
            )

    def test_aliases_and_entry_hooks(self):
        seen = []
        self.model.register_forward_pre_hook(
            lambda m, args: seen.append(m.offset[0].item())
        )
        rng = self.torch.get_rng_state()
        with self.guarded() as check:
            with self.assertRaises(ValueError), restore.guard(self.module, self.refs):
                self.fail("Unexpected nested restore")
            result = self.module.load_state_dict(self.state, True, False)
            self.assertEqual((result.missing_keys, result.unexpected_keys), ([], []))
            for _ in range(5):
                self.assertTrue(self.torch.equal(self.model(self.x), 3 * self.x))
            with self.assertRaises(ValueError):
                check.result()
        self.assertEqual(seen, [1] * 5)
        self.assertTrue(self.torch.equal(self.torch.get_rng_state(), rng))
        self.assertEqual(
            check.result(),
            dict(
                version=1,
                loads=1,
                parameters=2,
                aliases=3,
                verified=3,
                numel=6,
                forwards=5,
            ),
        )
        self.assertNotIn("load_state_dict", vars(self.module))
        self.assertNotIn("forward", vars(self.model))

    def test_invalid_or_discarded_weights(self):
        p = self.torch.nn.Parameter(self.x)
        dead = weakref.ref(self.torch.nn.Parameter(self.x))
        for changed in (
            [],
            [p],
            [dead],
            [*self.refs, weakref.ref(p)],
            [*self.refs, self.refs[0]],
        ):
            with (
                self.subTest(count=len(changed)),
                self.assertRaises(ValueError),
                restore.guard(self.module, changed),
            ):
                self.fail("Accepted an invalid weight list")
        self.module.outside = self.model.offset
        with self.assertRaises(ValueError), restore.guard(self.module, self.refs):
            self.fail("Unexpected alias outside model")

    def test_invalid_load_sources(self):
        alias = "model.alias.weight"
        value = self.state[alias]
        for src in (
            None,
            value.half(),
            value.double(),
            value.flatten(),
            self.model.left.weight.detach(),
        ):
            with (
                self.subTest(source=type(src).__name__),
                self.assertRaises(ValueError),
                self.guarded(),
            ):
                state = self.state.copy()
                if src is None:
                    del state[alias]
                else:
                    state[alias] = src
                self.module.load_state_dict(state)
                self.fail("Invalid alias accepted")
        with self.assertRaises(RuntimeError), self.guarded():
            self.module.load_state_dict(
                {k: v for k, v in self.state.items() if k != "other"}
            )

    def test_conflicting_alias_even_for_signed_zero(self):
        a = self.state["model.left.weight"].zero_()
        b = self.state["model.alias.weight"].fill_(-0.0)
        self.assertTrue(self.torch.equal(a, b))
        with self.assertRaises(ValueError), self.guarded():
            self.module.load_state_dict(self.state)
            self.fail("Accepted conflicting aliased bytes")

    def test_post_hook_corruption(self):
        def corrupt(owner, incompatible):
            with self.torch.no_grad():
                owner.model.offset.add_(1)

        self.module.register_load_state_dict_post_hook(corrupt)
        with self.assertRaises(ValueError), self.guarded():
            self.module.load_state_dict(self.state)
            self.fail("Failed to check actual restored bytes")

    def test_source_mutation_before_copy(self):
        def mutate(owner, state, *args):
            state["model.offset"].zero_()

        self.module.register_load_state_dict_pre_hook(mutate)
        with self.assertRaises(ValueError), self.guarded():
            self.module.load_state_dict(self.state)
            self.fail("Accepted a mutated input checkpoint")

    def test_permissive_or_replacement_load(self):
        for kwargs in (
            dict(strict=False),
            dict(strict=1),
            dict(assign=True),
            dict(assign=0),
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaises(ValueError),
                self.guarded(),
            ):
                self.module.load_state_dict(self.state, **kwargs)
                self.fail("Accepted unsupported restore")
        self.module.strict_loading = False
        with self.assertRaises(ValueError), self.guarded():
            self.module.load_state_dict(self.state)
            self.fail("Ignored Lightning's strict_loading")

    def test_missing_load_forward_or_abort(self):
        with self.assertRaises(ValueError), self.guarded() as check:
            pass
        with self.assertRaises(ValueError):
            check.result()
        with self.assertRaises(ValueError), self.guarded():
            self.module.load_state_dict(self.state)
        with self.assertRaisesRegex(RuntimeError, "abort"), self.guarded() as check:
            self.module.load_state_dict(self.state)
            self.model(self.x)
            raise RuntimeError("abort")
        with self.assertRaises(ValueError):
            check.result()

    def test_forward_before_load_and_caught_errors(self):
        seen = []
        self.model.register_forward_pre_hook(lambda m, args: seen.append(m))
        for run in (self.model, lambda x: self.model.forward(x)):
            with self.assertRaises(ValueError), self.guarded():
                with self.assertRaises(ValueError):
                    run(self.x)
                with self.assertRaises(ValueError):
                    self.module.load_state_dict(self.state)
        self.assertEqual(self.model.calls, 0)
        self.assertFalse(seen)

    def test_duplicate_and_bypassed_loads(self):
        with self.assertRaises(ValueError), self.guarded():
            self.torch.nn.Module.load_state_dict(self.module, self.state)
            self.fail("Bypassed load wrapper")
        for target in (self.module, self.model, self.model.left):
            with self.assertRaises(ValueError), self.guarded():
                self.module.load_state_dict(self.state)
                self.model(self.x)
                target.load_state_dict(target.state_dict())
                self.fail("Allowed a second load")

    @unittest.skipUnless(find_spec("pytorch_lightning"), "needs Lightning")
    def test_lightning_strategy_load(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp),
        ):
            from pytorch_lightning import LightningModule
            from pytorch_lightning.strategies.strategy import Strategy

            self.module = LightningModule()
            self.module.model = self.model
            self.module.register_buffer("other", self.torch.zeros(1))
            strategy = SimpleNamespace(lightning_module=self.module)
            # Real state_dict aliases can share serialized storage.
            self.module.load_state_dict(self.state)
            buffer = BytesIO()
            self.torch.save({"state_dict": self.module.state_dict()}, buffer)
            buffer.seek(0)
            checkpoint = self.torch.load(buffer, map_location="cpu", weights_only=True)
            with self.torch.no_grad():
                for p in self.module.parameters():
                    p.zero_()
            with self.guarded() as check:
                Strategy.load_model_state_dict(
                    strategy, checkpoint, strict=self.module.strict_loading
                )
                self.assertTrue(self.torch.equal(self.model(self.x), 3 * self.x))
            self.assertEqual(check.result()["verified"], 3)


if __name__ == "__main__":
    unittest.main()
