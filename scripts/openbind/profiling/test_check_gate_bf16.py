"""Portable receipt, failure and CPU harness checks."""

import importlib.util
import unittest
from copy import deepcopy

from scripts.openbind.profiling import check_gate_bf16 as probe
from scripts.openbind.profiling.test_residual_bf16 import example as residual


def example():
    sweeps = {s: dict.fromkeys(probe.FIELDS, 0) for s in probe.SWEEPS}
    cases = []
    for mode, case in zip(probe.MODES, residual()["cases"][:3], strict=True):
        pairs = case["pairs"]
        for r in pairs:
            r["extra_peak_mib"] = dict(native=1152.0, fused=576.0)
        cases.append(dict(**probe.mode_info(mode), pairs=pairs, **probe.summary(pairs)))
    return dict(**probe.header(), exact=True, sweeps=sweeps, cases=cases)


class GateBenchmark(unittest.TestCase):
    def test_controls(self):
        d = example()
        self.assertTrue(probe.validate(d))
        d["sweeps"]["unit"]["da"] = 1
        with self.assertRaises(ValueError):
            probe.validate(d)
        d.update(exact=False, cases=[])
        self.assertFalse(probe.validate(d))
        d["sweeps"]["unit"]["da"] = False
        with self.assertRaises(ValueError):
            probe.validate(d)

    def test_incomplete_or_unmatched(self):
        good = example()
        for change in (
            lambda d: d["cases"][1]["pairs"].pop(),
            lambda d: d["cases"][0]["pairs"][3]["order"].reverse(),
            lambda d: d["cases"][2].update(calls_per_arm=1),
            lambda d: d["cases"][1].update(wins=0),
            lambda d: d["cases"][2]["pairs"][7].update(exact=False),
            lambda d: d["cases"][0]["pairs"][2]["total_ms"].update(native=3.0),
            lambda d: d["sweeps"]["unit"].update(y=-1),
            lambda d: d.update(exact=1),
            lambda d: d.update(private="x"),
        ):
            doc = deepcopy(good)
            change(doc)
            with self.assertRaises(ValueError):
                probe.validate(doc)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch missing")
    def test_cpu_harness(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            zeros = dict.fromkeys(probe.FIELDS, 0)
            self.assertEqual(
                probe.sweeps(probe.native, "cpu"), dict.fromkeys(probe.SWEEPS, zeros)
            )
            changed = probe.sweeps(lambda a, b: -probe.native(a, b), "cpu")
            self.assertTrue(all(row["y"] > 0 for row in changed.values()))
            data = tuple(
                torch.randn((11, 17), dtype=torch.bfloat16, requires_grad=i < 2)
                for i in range(3)
            )
            y, da, db = probe.step(probe.native, "plain", data)
            probe.same((y, da, db), probe.step(probe.native, "checkpoint", data))
            probe.same((y,), probe.step(probe.native, "no_grad", data))
