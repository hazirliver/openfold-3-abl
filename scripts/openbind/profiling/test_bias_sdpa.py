"""FP32 SDPA receipt checks and CPU-only exercise of the math branch."""

import importlib.util
import json
import unittest
from itertools import permutations
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_sdpa as probe


def example(tokens=768):
    """Synthetic GPU receipt with two measured permutations per order."""
    errors = {
        ref: {k: dict(max_abs=0.0004, relative_l2=0.0001) for k in probe.VALUES}
        for ref in probe.REFERENCES
    }
    pairs = []
    for i in range(probe.WARMUP + probe.PAIRS):
        fwd = dict(strided=9.0, contiguous=6.0, sdpa=3.0)
        bwd = dict(strided=21.0, contiguous=18.0, sdpa=15.0)
        if i < probe.WARMUP:
            bwd["sdpa"] += 100.0
        else:
            bwd["sdpa"] += (-1.0, 0.0, 1.0)[i % 3]
        total = {k: fwd[k] + bwd[k] for k in fwd}
        pairs.append(
            dict(
                **probe.order(i),
                rng_equal=True,
                references_exact=True,
                forward_ms=fwd,
                backward_ms=bwd,
                block_ms=total,
                wall_ms={k: v + 0.5 for k, v in total.items()},
                extra_peak_mib=dict(strided=4972.5, contiguous=4972.5, sdpa=2376.0),
            )
        )
    return probe.receipt(tokens, errors, pairs)


class ReceiptTest(unittest.TestCase):
    def test_balanced_interleaved_timings(self):
        report = json.loads(json.dumps(example()))
        probe.validate(report, 768)
        self.assertTrue(report["speed_credit"])
        self.assertTrue(report["checks"]["within_tolerance"])
        self.assertEqual(report["sdpa_bias_stride"], [0, 768**2, 768, 1])
        rows = report["pairs"]
        orders = list(permutations(("strided", "contiguous", "sdpa")))
        self.assertEqual([tuple(r["order"]) for r in rows], orders * 3)
        self.assertEqual(sum(r["warmup"] for r in rows), 6)
        self.assertEqual(report["median_ms"]["block_ms"]["sdpa"], 18.0)
        for ref, savings in (("strided", 12.0), ("contiguous", 6.0)):
            self.assertEqual(report["wins"][ref]["block_ms"], 12)
            self.assertEqual(report["median_paired_saved_ms"][ref]["block_ms"], savings)

    def test_failed_numerics_are_reportable_without_credit(self):
        report = example()
        errors = report["checks"]["errors"]
        for ref in probe.REFERENCES:
            errors[ref]["bias_grad"]["relative_l2"] = 0.003
        result = probe.receipt(768, errors, report["pairs"])
        probe.validate(result, 768)
        self.assertTrue(result["timing_floor_met"])
        self.assertFalse(result["speed_credit"])
        self.assertFalse(result["checks"]["within_tolerance"])
        self.assertEqual(result["checks"]["max_relative_l2"], 0.003)
        result["speed_credit"] = True
        with self.assertRaises(ValueError):
            probe.validate(result, 768)

    def test_slow_wall_is_not_a_numerical_failure(self):
        report = example()
        for row in report["pairs"]:
            row["wall_ms"]["sdpa"] += 2.0
        result = probe.receipt(768, report["checks"]["errors"], report["pairs"])
        probe.validate(result, 768)
        self.assertTrue(result["checks"]["within_tolerance"])
        self.assertFalse(result["timing_floor_met"])
        self.assertFalse(result["speed_credit"])

    def test_reject_inconsistent_receipts(self):
        for path, value in (
            (("backend",), "MATH"),
            (("tokens",), 640),
            (("sdpa_bias_stride", 0), 1),
            (("sdpa_bias_shape", 1), False),
            (("scale",), 0.125),
            (("timed_mask_requires_grad",), True),
            (("checks", "dispatch", "backward"), 0),
            (("checks", "calls", "sdpa"), 1),
            (("checks", "masked_grad_zero"), False),
            (("checks", "errors", "strided", "mask_grad", "max_abs"), 0.7),
            (("checks", "errors", "contiguous", "bias_grad", "relative_l2"), -1.0),
            (("checks", "errors", "strided", "grad_pair", "max_abs"), float("nan")),
            (("checks", "errors", "strided", "grad_q", "relative_l2"), float("inf")),
            (("checks", "errors", "strided", "grad_pair_weight", "max_abs"), False),
            (("checks", "relative_l2_tolerance"), 0.03),
            (("pairs", 2, "order"), ["strided", "sdpa", "contiguous"]),
            (("pairs", 3, "extra_peak_mib", "sdpa"), 80000.0),
            (("pairs", 7, "warmup"), True),
            (("pairs", 8, "block_ms", "strided"), 3.0),
            (("pairs", 9, "wall_ms", "sdpa"), float("nan")),
            (("pairs", 10, "references_exact"), False),
            (("pairs", 11, "rng_equal"), False),
            (("wins", "strided", "wall_ms"), 7),
            (("median_paired_saved_ms", "contiguous", "block_ms"), 11.0),
            (("raw",), "unexpected"),
        ):
            with self.subTest(path=path):
                report = example()
                target = report
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(report, 768)
        report = example()
        report["pairs"].pop()
        with self.assertRaises(ValueError):
            probe.validate(report, 768)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class CpuTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_math_replay(self):
        before = probe.layout.state(False)
        result = probe.run()
        probe.layout.same(before, probe.layout.state(False))
        self.assertEqual(result["backend"], "MATH")
        self.assertNotIn("pairs", result)
        checks = result["checks"]
        self.assertEqual(checks["dispatch"], dict(forward=2, backward=1))
        self.assertTrue(checks["within_tolerance"] and checks["masked_grad_zero"])
        for values in checks["errors"].values():
            self.assertEqual(set(values), set(probe.VALUES))
            self.assertIn("bias_grad", values)
            self.assertIn("mask_grad", values)
        with self.assertRaises(ValueError):
            probe.validate(result, 768)

    def test_references_match_original_timed_block(self):
        meta = probe.metadata(13, False)
        data = probe.layout.fixture(meta)
        answers = {}
        for arm in probe.ARMS:
            answers[arm] = probe.block(data, arm, meta)
            if arm != "sdpa":
                probe.layout.same(answers[arm], probe.layout.block(*data, arm, meta))
        errors = {ref: {} for ref in probe.REFERENCES}
        probe.compare(answers, errors)
        self.assertEqual(set(errors["strided"]), set(probe.VALUES[:-2]))
        answers["sdpa"][0].fill_(float("nan"))
        with self.assertRaises(ValueError):
            probe.compare(answers, errors)

    def test_missing_backend_and_gradient_fail_closed(self):
        with (
            patch(
                "torch.nn.functional.scaled_dot_product_attention", lambda q, *a, **k: q
            ),
            self.assertRaises((ValueError, RuntimeError)),
        ):
            probe.run()
        meta = probe.metadata(13, False)
        meta["sdpa_bias_stride"][0] = 1
        with self.assertRaises(ValueError):
            probe.block(probe.layout.fixture(meta), "sdpa", meta, audit=dict(calls=0))


if __name__ == "__main__":
    unittest.main()
