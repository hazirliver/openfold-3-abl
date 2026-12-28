"""Portable H100 receipt checks and CPU parity for the residual benchmark."""

import importlib.util
import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import check_residual_bf16 as probe


def example(tokens=768):
    """Synthetic H100 receipt for the standalone and collector checks."""
    cases = []
    for layout in probe.LAYOUTS:
        for mode in probe.MODES:
            pairs = []
            for i in range(probe.WARMUP + probe.PAIRS):
                warmup = i < probe.WARMUP
                order = list(probe.ARMS if i % 2 == 0 else probe.ARMS[::-1])
                forward = dict(native=2.0 if warmup else 0.5, fused=0.3)
                backward = dict.fromkeys(probe.ARMS, 0.0 if mode == "no_grad" else 0.2)
                total = {k: forward[k] + backward[k] for k in probe.ARMS}
                pairs.append(
                    dict(
                        order=order,
                        warmup=warmup,
                        exact=True,
                        rng_equal=True,
                        forward_ms=forward,
                        backward_ms=backward,
                        total_ms=total,
                        extra_peak_mib=dict(native=288.0, fused=144.0),
                    )
                )
            cases.append(
                dict(
                    **probe.case_metadata(tokens, layout, mode),
                    pairs=pairs,
                    **probe.summary(pairs),
                )
            )
    return dict(**probe.metadata(tokens), cases=cases)


class TestReceipt(unittest.TestCase):
    def test_summary_and_roundtrip(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        for case in row["cases"]:
            self.assertEqual(case["wins"], 20)
            self.assertAlmostEqual(case["median_paired_saved_ms"], 0.2)

    def test_reject_changed_receipts(self):
        for key, value in [
            ("order", ["fused", "native"]),
            ("warmup", 1),
            ("exact", False),
            ("rng_equal", False),
            ("forward_ms", dict(native=0.0, fused=0.3)),
            ("total_ms", dict(native=2.0, fused=float("nan"))),
        ]:
            row = example()
            row["cases"][0]["pairs"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate(row)
        for key, value in [
            ("wins", 0),
            ("layout", "transposed"),
            ("pairs", []),
            ("output_stride", [1, 2, 3, 4]),
        ]:
            row = example()
            row["cases"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate(row)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class TestResidual(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.enterContext(torch.random.fork_rng(devices=[]))

    def test_cpu_rehearsal(self):
        row = probe.run()
        self.assertTrue(row["simulated"])
        self.assertEqual(len(row["cases"]), 6)
        for case in row["cases"]:
            self.assertNotIn("pairs", case)
            self.assertEqual(case["output_stride"], case["residual_stride"])
            self.assertTrue(case["checks"]["rng_equal"])
            self.assertTrue(case["checks"]["exact"])

    def test_reject_skipping_intermediate_rounding(self):
        def wrong(x, u, m):
            return (x.float() + u.float() * m.float()).bfloat16()

        with (
            patch("scripts.openbind.profiling.residual_bf16.residual_bf16", wrong),
            self.assertRaises(ValueError),
        ):
            probe.run()

    def test_signed_zero_and_dense_upstream(self):
        import torch

        from scripts.openbind.profiling.residual_bf16 import residual_bf16

        x = torch.full((1, 4, 4, 128), -0.0, dtype=torch.bfloat16).transpose(1, 2)
        x.requires_grad_()
        u = torch.full(x.shape, -1.0, dtype=x.dtype, requires_grad=True)
        mask = x.new_zeros(1, 1, 4, 128)
        y = residual_bf16(x, u, mask)
        probe.same([x], [y])
        with self.assertRaises(ValueError):
            probe.same([x], [-y])
        dy = torch.randn_like(u)
        probe.same(torch.autograd.grad(y, (x, u), dy), (dy, dy * mask))

    def test_guard(self):
        import torch

        from scripts.openbind.profiling.residual_bf16 import residual_bf16

        x = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16)
        m = x.new_ones(1, 1, 4, 128)
        for args in (
            (x.float(), x, m),
            (x, x.transpose(1, 2), m),
            (x, x, m.expand_as(x)),
            (x, x, m.clone().requires_grad_()),
        ):
            with self.assertRaises(ValueError):
                residual_bf16(*args)


if __name__ == "__main__":
    unittest.main()
