"""Synthetic initialization clocks and optional CPU RNG equivalence checks."""

import json
import random
import unittest
import weakref
from contextlib import ExitStack
from functools import cached_property
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock
from scripts.openbind.profiling import rank_clock_init as probe
from scripts.openbind.profiling.test_rank_clock import example as clock_example


def example(rank=0):
    return dict(
        version=1,
        rank=rank,
        calls=2,
        numel=36,
        elapsed_ns=25,
        outside_calls=0,
        outside_numel=0,
        outside_elapsed_ns=0,
    )


class Weight:
    def __init__(self, size):
        self.size = size

    def numel(self):
        return self.size


class InitTests(unittest.TestCase):
    def setUp(self):
        self.refs = []

        def initialize(weights, scale=1.0, fan="fan_in"):
            self.refs.append(weakref.ref(weights))
            return scale, fan

        self.module = module = SimpleNamespace(trunc_normal_init_=initialize)
        self.initialize = initialize

        class Runner:
            @cached_property
            def lightning_module(self):
                return (
                    module.trunc_normal_init_(Weight(12), 2),
                    module.trunc_normal_init_(weights=Weight(24), fan="fan_out"),
                )

        self.runner = Runner
        self.original = Runner.lightning_module.func
        self.enterContext(
            patch.object(
                probe, "_targets", return_value=(Runner.lightning_module, module)
            )
        )

    def test_timing_inside_and_outside_cached_property(self):
        ticks = [10, 17, 29, 40, 53, 67, 81, 90]
        with (
            patch.object(probe, "perf_counter_ns", side_effect=ticks),
            probe.observe(3) as observer,
        ):
            with self.assertRaises(ValueError):
                observer.result()
            self.module.trunc_normal_init_(Weight(8))
            instance = self.runner()
            result = instance.lightning_module
            self.assertIs(result, instance.lightning_module)
            self.assertEqual(result, ((2, "fan_in"), (1.0, "fan_out")))
            self.module.trunc_normal_init_(Weight(4))
            self.assertTrue(all(r() is None for r in self.refs))
            row = observer.result()
            self.assertEqual(
                row,
                dict(
                    example(3), outside_calls=2, outside_numel=12, outside_elapsed_ns=16
                ),
            )
            self.assertIs(probe.validate(row, 3, clock_example(3, stop=10)), row)
            self.assertEqual(len(self.refs), 4)
        self.assertIs(self.module.trunc_normal_init_, self.initialize)
        self.assertIs(self.runner.lightning_module.func, self.original)
        with self.assertRaises(ValueError):
            observer.result()

    def test_outer_rank_timer_and_unwind(self):
        with ExitStack() as stack:
            clock = rank_clock._Clock(stack, 0, 10)
            observer = stack.enter_context(probe.observe(0))
            clock.hook(self.runner.lightning_module, "func", detail="model")
            with self.assertRaises(ValueError), probe.observe(0):
                self.fail("Nested observers should fail")
            _ = self.runner().lightning_module
            row = observer.result()
            self.assertLessEqual(row["elapsed_ns"], clock.details["model"])
            self.assertEqual(row["outside_calls"], 0)
        self.assertIs(self.runner.lightning_module.func, self.original)
        self.assertIs(self.module.trunc_normal_init_, self.initialize)

    def test_failures_do_not_install_or_publish(self):
        for rank in (-1, 8, False, "0"):
            with self.assertRaises(ValueError), probe.observe(rank):
                self.fail("Unexpected rank")
        with probe.observe(0) as observer:
            _ = self.runner().lightning_module
            _ = self.runner().lightning_module
            with self.assertRaises(ValueError):
                observer.result()

        def fail(*args, **kwargs):
            raise RuntimeError("initializer failed")

        self.module.trunc_normal_init_ = fail
        with (
            self.assertRaisesRegex(RuntimeError, "initializer failed"),
            probe.observe(0),
        ):
            _ = self.runner().lightning_module
        self.assertIs(self.module.trunc_normal_init_, fail)
        self.assertIs(self.runner.lightning_module.func, self.original)

    def test_counts_and_bounds(self):
        clocks = [clock_example(r, stop=10) for r in range(8)]
        rows = json.loads(json.dumps([example(r) for r in range(8)]))
        self.assertIs(probe.verify(rows, clocks), rows)
        for change in (
            dict(version=True),
            dict(rank=1),
            dict(calls=0),
            dict(calls=3),
            dict(numel=1),
            dict(numel=99),
            dict(elapsed_ns=0),
            dict(elapsed_ns=clocks[0]["details_ns"]["model"] + 1),
            dict(outside_calls=1),
            dict(outside_numel=-1),
            dict(outside_elapsed_ns=1),
            dict(outside_calls=1, outside_numel=2, outside_elapsed_ns=1),
            dict(private=1),
        ):
            with self.subTest(fields=change), self.assertRaises(ValueError):
                probe.verify([rows[0] | change, *rows[1:]], clocks)
        for group, parent in (
            (rows[:-1], clocks),
            (rows, clocks[::-1]),
            (rows, [clock_example(0), *clocks[1:]]),
        ):
            with self.assertRaises(ValueError):
                probe.verify(group, parent)
        outside = dict(
            example(),
            outside_calls=1,
            outside_numel=4,
            outside_elapsed_ns=clocks[0]["elapsed_ns"],
        )
        with self.assertRaises(ValueError):
            probe.validate(outside, 0, clocks[0])


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "numpy", "scipy")), "optional CPU runtime"
)
class RealInitializerTest(unittest.TestCase):
    def test_actual_linear_constructor_matches_both_random_streams(self):
        import numpy as np
        import torch

        from openfold3.core.model.primitives import initialization
        from openfold3.core.model.primitives.linear import Linear

        class Runner:
            @cached_property
            def lightning_module(self):
                return torch.nn.Sequential(
                    Linear(3, 4),
                    Linear(4, 6, init="relu"),
                    Linear(6, 2, init="final"),
                )

        def seeded():
            np.random.seed(42)
            torch.random.default_generator.manual_seed(42)
            random.seed(42)
            module = Runner().lightning_module
            return (
                module.state_dict(),
                np.random.get_state(),
                torch.get_rng_state(),
                random.getstate(),
            )

        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        self.enterContext(torch.random.fork_rng(devices=[]))
        expected, numpy_before, torch_before, python_before = seeded()
        with (
            patch.object(
                probe,
                "_targets",
                return_value=(Runner.lightning_module, initialization),
            ),
            probe.observe(0) as observer,
        ):
            actual, numpy_after, torch_after, python_after = seeded()
            row = observer.result()
        self.assertEqual((row["calls"], row["numel"], row["outside_calls"]), (2, 36, 0))
        self.assertGreater(row["elapsed_ns"], 0)
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            self.assertTrue(
                torch.equal(
                    expected[key].view(torch.uint8), actual[key].view(torch.uint8)
                )
            )
        self.assertEqual(python_before, python_after)
        self.assertTrue(torch.equal(torch_before, torch_after))
        self.assertEqual(numpy_before[0], numpy_after[0])
        self.assertTrue(np.array_equal(numpy_before[1], numpy_after[1]))
        self.assertEqual(numpy_before[2:], numpy_after[2:])


if __name__ == "__main__":
    unittest.main()
