"""CPU checks for the draw-only resume diagnostic, without loading a model."""

import random
import struct
import subprocess
import sys
import unittest
from functools import partial
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_uniform as probe


class ImportTest(unittest.TestCase):
    def test_stdlib_import(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import sys, scripts.openbind.profiling.rank_clock_uniform\n"
                "assert not {'torch','numpy','scipy','openfold3'} & sys.modules.keys()",
            ],
            check=True,
        )


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "numpy", "scipy")), "optional CPU runtime"
)
class UniformTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from openfold3.core.model.primitives import initialization

        cls.init = initialization
        cls.np, cls.torch = initialization.np, initialization.torch

    def setUp(self):
        self.addCleanup(self.np.random.set_state, self.np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        self.enterContext(self.torch.random.fork_rng(devices=[]))
        self.seed()

    def seed(self, cached=True):
        self.np.random.seed(3421)
        self.torch.random.default_generator.manual_seed(42)
        random.seed(11)
        if cached:
            self.np.random.standard_normal()
        self.assertEqual(self.np.random.get_state()[3], int(cached))

    def streams(self):
        name, keys, pos, cached, gaussian = self.np.random.get_state()
        return (
            name,
            keys.tobytes(),
            pos,
            cached,
            struct.pack(">d", gaussian),
            random.getstate(),
            self.torch.get_rng_state().numpy().tobytes(),
        )

    def test_check_preserves_live_state_including_gaussian(self):
        dist = self.init.truncnorm
        original = dist.random_state
        before = self.streams()
        self.assertIsNone(probe.check_sampler(self.init))
        self.assertIs(dist.random_state, original)
        self.assertEqual(self.streams(), before)
        # Simulate a change to the proposed draw count. Even a failing check
        # must leave the caller's live stream untouched.
        with (
            patch.object(probe, "_discard", lambda g, n: g.uniform(size=n + 1)),
            self.assertRaises(ValueError),
        ):
            probe.check_sampler(self.init)
        self.assertEqual(self.streams(), before)

    def test_real_stock_draws_match_each_call(self):
        torch = self.torch
        calls = [((1, 1), 1.0), ((17, 31), 2.0), ((128, 512), 1.0), ((313, 2), 2.0)]
        for cached in (False, True):
            self.seed(cached)
            expected = []
            for shape, scale in calls:
                weight = torch.nn.Parameter(torch.ones(shape))
                self.init.trunc_normal_init_(weight, scale=scale)
                self.assertTrue(torch.isfinite(weight).all())
                self.assertNotEqual(weight.count_nonzero().item(), 0)
                expected.append(self.streams())
            next_value = self.np.random.standard_normal()
            self.seed(cached)
            for (shape, scale), after in zip(calls, expected, strict=True):
                weight = torch.nn.Parameter(torch.ones(shape))
                version = weight._version
                grad = torch.is_grad_enabled()
                self.assertIsNone(probe.advance(self.init, weight, scale))
                self.assertEqual(self.streams(), after)
                self.assertEqual(weight.count_nonzero().item(), 0)
                self.assertEqual(weight._version, version + 1)
                self.assertTrue(weight.requires_grad)
                self.assertIsNone(weight.grad)
                self.assertEqual(torch.is_grad_enabled(), grad)
            self.assertEqual(next_value, self.np.random.standard_normal())

    def test_mixed_construction_and_strict_overwrite(self):
        from openfold3.core.model.primitives.linear import Linear

        torch = self.torch

        def build():
            return torch.nn.Sequential(
                Linear(3, 4), Linear(4, 5, init="relu"), Linear(5, 6, init="glorot")
            )

        stock = build()
        expected = self.streams()
        self.seed()
        probe.check_sampler(self.init)
        with patch.object(
            self.init, "trunc_normal_init_", partial(probe.advance, self.init)
        ):
            replay = build()
        self.assertEqual(self.streams(), expected)
        for i in (0, 1):
            self.assertEqual(replay[i].weight.count_nonzero().item(), 0)
            self.assertFalse(torch.equal(replay[i].weight, stock[i].weight))
        self.assertTrue(torch.equal(replay[2].weight, stock[2].weight))
        replay.load_state_dict(stock.state_dict(), strict=True)
        for name, value in stock.state_dict().items():
            self.assertTrue(torch.equal(value, replay.state_dict()[name]))

    def test_rebound_sampler_or_generator_is_rejected(self):
        weight = self.torch.nn.Parameter(self.torch.ones(2, 3))
        probe.check_sampler(self.init)
        before = self.streams()
        dist = self.init.truncnorm
        for obj, attr, replacement in (
            (self.init, "truncnorm", type(dist)(name=dist.name, seed=3)),
            (dist, "_random_state", self.np.random.RandomState(8)),
            (dist, "_random_state", self.np.random.default_rng(8)),
            (dist, "_rvs", lambda *a, **k: None),
            (self.np.random, "uniform", self.np.random.RandomState(9).uniform),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, replacement):
                with self.assertRaises(ValueError):
                    probe.check_sampler(self.init)
                with self.assertRaises(ValueError):
                    probe.advance(self.init, weight)
                self.assertEqual(self.streams(), before)
                self.assertTrue(weight.eq(1).all())

    def test_guards_precede_draws_and_writes(self):
        torch = self.torch
        p = torch.nn.Parameter
        weight = p(torch.ones(3, 4))
        busy = p(torch.ones(3, 4))
        busy.grad = torch.zeros_like(busy)
        invalid = [
            torch.ones(2, 2),
            p(torch.ones(4)),
            p(torch.ones(1, 2, 3)),
            p(torch.ones(0, 3)),
            p(torch.ones(3, 4).double()),
            p(torch.ones(3, 4).bfloat16()),
            p(torch.ones(3, 4).t()),
            p(torch.ones(3, 4)[1:]),
            p(torch.ones(1, 4).expand(3, 4)),
            p(torch.ones(3, 4).to_sparse()),
            p(torch.empty(2, 3, device="meta")),
            busy,
        ]
        bad_kwargs = [
            {"scale": s}
            for s in (0.0, 3.0, float("nan"), True, 1, self.np.float64(1.0))
        ] + [{"fan": f} for f in ("fan_out", "fan_avg", None)]
        before = self.streams()
        for target, kwargs in [
            *((item, {}) for item in invalid),
            *((weight, kw) for kw in bad_kwargs),
        ]:
            version = target._version
            with self.assertRaises(ValueError):
                probe.advance(self.init, target, **kwargs)
            self.assertEqual(target._version, version)
            self.assertEqual(self.streams(), before)


if __name__ == "__main__":
    unittest.main()
