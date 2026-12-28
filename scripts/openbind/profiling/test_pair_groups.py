"""Validate the checkpoint screen receipt and exercise the small CPU stack."""

import importlib.util
import itertools
import json
import unittest
import warnings
from collections import Counter

from scripts.openbind.profiling import check_pair_groups as probe


def example():
    checks, rows = [], []
    for i in range(2):
        checks.append(
            dict(
                seed=101 + i,
                valid_tokens=383 - i,
                rng_equal=True,
                inputs_unchanged=True,
                replay_order_verified=True,
                cueq_attention=192,
                cueq_multiply=192,
                comparisons={
                    arm: {
                        part: dict(different=0, max_relative_l2=0.0)
                        for part in ("outputs", "inputs", "parameters")
                    }
                    for arm in ("repeat", "2", "4")
                },
            )
        )
    for i, order in enumerate(probe.orders()):
        rows.append(
            dict(
                seed=201 + i,
                valid_tokens=383 - i,
                order=list(order),
                warmup=i < 2,
                wall_ms={"1": 1120.0 + i, "2": 1100.0 + i, "4": 1095.0 + i},
                forward_host_ms=dict.fromkeys(order, 360.0),
                forward_cuda_ms=dict.fromkeys(order, 361.0),
                backward_cuda_ms=dict.fromkeys(order, 730.0),
                extra_peak_mib={k: float(int(k) * 2048) for k in order},
            )
        )
    return {
        **probe.metadata(),
        "samples": rows,
        "checks": checks,
        **probe.summary(rows),
    }


class GroupReport(unittest.TestCase):
    def test_measured_orders_and_paired_deltas(self):
        report = json.loads(json.dumps(example()))
        self.assertEqual(probe.validate(report), report)
        warm = [r for r in report["samples"] if r["warmup"]]
        measured = [r for r in report["samples"] if not r["warmup"]]
        self.assertEqual(len(warm), 2)
        expected = dict.fromkeys(itertools.permutations(("1", "2", "4")), 2)
        self.assertEqual(Counter(tuple(r["order"]) for r in measured), expected)
        self.assertEqual(report["median_wall_ms"]["1"], 1127.5)
        self.assertEqual(report["median_paired_saved_ms"], {"2": 20.0, "4": 25.0})

    def test_finite_drift_is_recorded(self):
        report = example()
        parts = report["checks"][1]["comparisons"]["2"]
        parts["parameters"] = dict(different=39, max_relative_l2=0.034)
        probe.validate(report)
        parts["parameters"]["different"] = 0
        with self.assertRaises(ValueError):
            probe.validate(report)

    def test_corrupt_evidence(self):
        for path, value in [
            (("checks", 0, "rng_equal"), 1),
            (("checks", 1, "cueq_multiply"), 191),
            (("checks", 1, "comparisons", "4", "inputs", "different"), 3),
            (("samples", 3, "order"), ["2", "4", "1"]),
            (("samples", 4, "backward_cuda_ms", "2"), float("nan")),
            (("samples", 5, "extra_peak_mib", "1"), 61441),
            (("samples", 6, "wall_ms", "1"), True),
            (("samples", 12, "valid_tokens"), 383),
            (("median_paired_saved_ms", "4"), 20.0),
            (("blocks",), 4),
            (("unknown",), 0),
        ]:
            with self.subTest(path=path):
                report = example()
                obj = report
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(report)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Needs OF3 environment")
    def test_cpu_dry_run(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CUDA is not available.*")
            dry = probe.run(False)
        self.assertEqual(dry["blocks"], 4)
        self.assertNotIn("samples", dry)
        with self.assertRaises(ValueError):
            probe.validate(dry)
        for check in dry["checks"]:
            self.assertTrue(check["rng_equal"] and check["replay_order_verified"])
            self.assertEqual(check["cueq_attention"], 0)
            for comparison in check["comparisons"].values():
                for part in comparison.values():
                    self.assertEqual(part["different"], 0)


if __name__ == "__main__":
    unittest.main()
