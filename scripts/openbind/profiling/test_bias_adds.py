"""Portable receipt checks and optional CPU/SM90 ordered-addition tests."""

import json
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from itertools import permutations
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_adds as probe


def example(tokens=768):
    """Synthetic successful receipt for the stdlib-only staged reader."""
    if tokens != 768:
        raise ValueError("Expected 768")
    pairs = {}
    for mode in probe.CALLS:
        rows = []
        for i in range(probe.WARMUP + probe.PAIRS):
            forward = dict(strided=9.0, contiguous=6.0, fused=5.0)
            backward = (
                dict(strided=21.0, contiguous=18.0, fused=17.0)
                if mode == "checkpoint"
                else dict.fromkeys(probe.ARMS, 12.0)
            )
            backward["fused"] += 100.0 if i < probe.WARMUP else (i % 3 - 1) / 4
            total = {a: forward[a] + backward[a] for a in probe.ARMS}
            rows.append(
                dict(
                    **probe.order(i),
                    exact=True,
                    rng_equal=True,
                    forward_ms=forward,
                    backward_ms=backward,
                    block_ms=total,
                    wall_ms={a: t + 0.5 for a, t in total.items()},
                    extra_peak_mib=dict(
                        strided=4500.0, contiguous=4600.0, fused=4800.0
                    ),
                )
            )
        pairs[mode] = rows
    return probe.receipt(pairs)


class ReceiptTests(unittest.TestCase):
    def test_balanced_orders_and_warmup(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row, 768)
        self.assertTrue(row["speed_credit"])
        self.assertEqual(
            row["checkpoint_floor_ms"], {"strided": 6.0, "contiguous": 1.0}
        )
        for name, case in row["cases"].items():
            orders = permutations(("strided", "contiguous", "fused"))
            self.assertEqual(
                [tuple(r["order"]) for r in case["pairs"]], list(orders) * 3
            )
            self.assertEqual(sum(r["warmup"] for r in case["pairs"]), 6)
            self.assertEqual(case["max_extra_peak_mib"]["fused"], 4800.0)
            self.assertEqual(case["wins"]["strided"]["wall_ms"], 12)
            expected = (8.0, 2.0) if name == "checkpoint" else (4.0, 1.0)
            for arm, delta in zip(probe.layout.ARMS, expected, strict=True):
                for key in ("block_ms", "wall_ms"):
                    self.assertEqual(case["median_paired_saved_ms"][arm][key], delta)

    def test_strict_checkpoint_event_and_wall_thresholds(self):
        for arm, delta in (("strided", 2.0), ("contiguous", 1.0)):
            for metric in ("block_ms", "wall_ms"):
                pairs = {m: case["pairs"] for m, case in example()["cases"].items()}
                for row in pairs["checkpoint"]:
                    row[metric][arm] -= delta
                    if metric == "block_ms":
                        row["backward_ms"][arm] -= delta
                report = probe.receipt(pairs)
                probe.validate(report)
                self.assertFalse(report["speed_credit"])
                report["speed_credit"] = True
                with self.assertRaises(ValueError):
                    probe.validate(report)

    def test_regression_is_reportable(self):
        pairs = {m: case["pairs"] for m, case in example()["cases"].items()}
        for row in pairs["checkpoint"]:
            row["wall_ms"]["fused"] += 10.0
        report = probe.receipt(pairs)
        probe.validate(report)
        self.assertFalse(report["speed_credit"])
        self.assertEqual(report["cases"]["checkpoint"]["wins"]["strided"]["wall_ms"], 0)

    def test_tampering(self):
        for path, value in (
            (("version",), True),
            (("tokens",), 384),
            (("layout", "bias_stride", "strided", 4), 1),
            (("checks", "calls", "checkpoint", "fused"), 1),
            (("checks", "audited", 0), "private"),
            (("checks", "byte_equal"), False),
            (("checks", "rng_equal"), 1),
            (("checks", "ordered_rounding"), False),
            (("cases", "plain", "pairs", 0, "warmup"), False),
            (("cases", "plain", "pairs", 7, "order"), ["fused"]),
            (("cases", "plain", "pairs", 8, "block_ms", "fused"), 50.0),
            (("cases", "checkpoint", "pairs", 7, "wall_ms", "fused"), True),
            (("cases", "checkpoint", "pairs", 8, "extra_peak_mib", "fused"), 80000.0),
            (
                ("cases", "checkpoint", "pairs", 9, "forward_ms", "strided"),
                float("nan"),
            ),
            (("cases", "checkpoint", "pairs", 10, "exact"), False),
            (("cases", "checkpoint", "pairs", 11, "rng_equal"), False),
            (("cases", "checkpoint", "wins", "contiguous", "wall_ms"), 11),
            (
                (
                    "cases",
                    "checkpoint",
                    "median_paired_saved_ms",
                    "strided",
                    "block_ms",
                ),
                10.0,
            ),
            (("checkpoint_floor_ms", "strided"), 5.9),
            (("raw",), "private"),
        ):
            with self.subTest(path=path):
                report = example()
                target = report
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(report)
        report = example()
        report["cases"]["checkpoint"]["pairs"].pop()
        with self.assertRaises(ValueError):
            probe.validate(report)
        with self.assertRaises(ValueError):
            probe.validate(example(), 384)

    def test_safe_failure_counts(self):
        for exc, counts in (
            (probe.Mismatch(7), {"mismatched_elements": 7}),
            (RuntimeError("private"), {"errors": 1}),
        ):
            with (
                patch.object(sys, "argv", ["check_bias_adds.py"]),
                patch.object(probe, "run", side_effect=exc),
                self.assertRaises(SystemExit) as failure,
            ):
                probe.main()
            self.assertEqual(json.loads(failure.exception.code), counts)


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class MathTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.meta = probe.layout.metadata(13, False)
        self.data = probe.layout.fixture(self.meta)

    def test_cpu_and_checkpoint(self):
        rng = probe.layout.state(False)
        report = probe.run()
        self.assertNotIn("speed_credit", report)
        checks = report["checks"]
        self.assertEqual(checks["calls"]["checkpoint"], dict.fromkeys(probe.ARMS, 2))
        self.assertEqual(checks["calls"]["plain"], dict.fromkeys(probe.ARMS, 1))
        self.assertTrue(checks["byte_equal"] and checks["rng_equal"])
        self.assertEqual(len(checks["audited"]), 14)
        for mode in probe.CALLS:
            for arm in probe.ARMS:
                actual = probe.block(self.data, self.meta, arm, mode)
                oracle = probe.layout.block(*self.data, "strided", self.meta)
                probe.same(actual, oracle)
        probe.layout.same(rng, probe.layout.state(False))
        with self.assertRaises(ValueError):
            probe.validate(report)

    def test_signed_zero_and_reassociation(self):
        import torch

        a = torch.tensor([0.0, -0.0])
        b = torch.zeros_like(a)
        self.assertTrue(torch.equal(a, b))
        with self.assertRaises(probe.Mismatch) as mismatch:
            probe.same((a,), (b,))
        self.assertEqual(mismatch.exception.count, 1)
        with (
            patch.object(probe, "_ordered", lambda x, m, b: x + (m + b)),
            self.assertRaises(probe.Mismatch),
        ):
            probe.rounding(self.meta, False)

    def test_reject_layout_drift(self):
        import torch

        inputs, mask, _ = self.data
        scores, bias, _ = probe.layout.prepare(inputs, mask, "strided", self.meta, True)
        for args in (
            (scores.transpose(-2, -1), mask, bias),
            (scores, mask.half(), bias),
            (scores, mask, bias.contiguous()),
            (scores[..., :-1], mask, bias),
            (scores, mask, torch._neg_view(bias)),
        ):
            with self.assertRaises(ValueError):
                probe._ordered(*args)

    def test_corrupted_replay_and_gradient_abort(self):
        import torch

        original = probe.block
        for fault in ("replay", "gradient", "rng"):

            def corrupt(*args, audit, fault=fault, **kwargs):
                result = original(*args, **kwargs, audit=audit)
                if args[2:4] == ("fused", "checkpoint"):
                    if fault == "replay":
                        audit["intermediates"][1][0].add_(1)
                    elif fault == "gradient":
                        result[-1].add_(1)
                    else:
                        torch.rand(1)
                return result

            with (
                self.subTest(fault=fault),
                torch.random.fork_rng(devices=[]),
                patch.object(probe, "block", corrupt),
                self.assertRaises(ValueError),
            ):
                probe.parity(self.data, self.meta, False)


@unittest.skipUnless(find_spec("triton"), "Requires Triton")
class KernelTests(unittest.TestCase):
    def test_sm90_offline(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        if (
            not triton.__version__.startswith("3.6.")
            or os.getenv("TRITON_INTERPRET") == "1"
        ):
            self.skipTest("PTX assertions target Triton 3.6 compiler")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TRITON_CACHE_DIR=tmp),
        ):
            source = ASTSource(
                probe.kernel(),
                signature=dict.fromkeys(("X", "M", "B", "Y"), "*fp32"),
                constexprs={},
                attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
            )
            compiled = triton.compile(
                source, target=GPUTarget("cuda", 90, 32), options=probe.OPTIONS
            )
            self.assertTrue(compiled.asm["cubin"])
            ptx = compiled.asm["ptx"]
            lanes = 16 * 128 // (4 * 32)
            self.assertEqual(ptx.count("add.rn.f32"), 2 * lanes)
            self.assertEqual(ptx.count("st.global.v4.b32"), lanes // 4)
            for forbidden in ("add.ftz.", "ld.local", "st.local", "atom."):
                self.assertNotIn(forbidden, ptx)


if __name__ == "__main__":
    unittest.main()
