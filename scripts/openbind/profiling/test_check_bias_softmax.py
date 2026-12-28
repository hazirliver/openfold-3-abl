"""Portable replay of the synthetic softmax receipt and tiny CPU block tests."""

import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_softmax as probe


def build():
    return {
        k: dict(
            sm=90,
            threads=128,
            registers=96,
            local_bytes=0,
            shared_bytes=12288 if k == "strided" else 0,
        )
        for k in ("strided", "contiguous", "backward")
    }


def pairs():
    result = {}
    for mode in probe.CALLS:
        result[mode] = rows = []
        for i in range(probe.adds.WARMUP + probe.adds.PAIRS):
            warmup = i < probe.adds.WARMUP
            forward = dict(ordered=6.0, strided=5.0, packed=5.5)
            if warmup:
                forward["strided"] += 60
            backward = (
                dict(ordered=10.0, strided=8.5, packed=9.0)
                if mode == "checkpoint"
                else dict.fromkeys(probe.ARMS, 5.0)
            )
            total = {a: forward[a] + backward[a] for a in probe.ARMS}
            rows.append(
                dict(
                    order=list(probe.ORDERS[i % 6]),
                    warmup=warmup,
                    exact=True,
                    rng_equal=True,
                    forward_ms=forward,
                    backward_ms=backward,
                    block_ms=total,
                    wall_ms={a: v + 0.25 for a, v in total.items()},
                    extra_peak_mib=dict(ordered=9000.0, strided=8500.0, packed=8600.0),
                )
            )
    return result


def example(tokens=768):
    if tokens != 768:
        raise ValueError("Only 768 is supported")
    return probe.receipt(build(), pairs())


class ReceiptTest(unittest.TestCase):
    def test_roundtrip(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row, 768)
        self.assertTrue(row["speed_credit"])
        self.assertEqual(row["eligible"], dict(strided=True, packed=False))
        self.assertEqual(row["projected_ms_per_update"]["strided"]["block_ms"], 60.0)
        for case in row["cases"].values():
            self.assertEqual(case["wins"]["strided"]["forward_ms"], 12)
            self.assertEqual(case["median_ms"]["forward_ms"]["strided"], 5.0)
        out = StringIO()
        with (
            patch.object(sys, "argv", ["probe", "--hopper", "--tokens", "768"]),
            patch.object(probe, "run", return_value=row),
            redirect_stdout(out),
        ):
            probe.main()
        self.assertEqual(json.loads(out.getvalue()), row)

    def test_preserve_rejections(self):
        for field in ("wall_ms", "block_ms", "peak", "spill"):
            inputs, stats = pairs(), build()
            if field == "peak":
                inputs["operator"][-1]["extra_peak_mib"]["strided"] = 9000.03125
            elif field == "spill":
                stats["backward"]["local_bytes"] = 4
            else:
                for item in inputs["checkpoint"]:
                    item[field]["strided"] += 0.5
                    if field == "block_ms":
                        item["backward_ms"]["strided"] += 0.5
            row = probe.receipt(stats, inputs)
            probe.validate(row)
            self.assertFalse(row["speed_credit"])
            row["speed_credit"] = True
            with self.assertRaises(ValueError):
                probe.validate(row)

    def test_reject_altered(self):
        for field in (
            "exact",
            "warmup",
            "rng_equal",
            "order",
            "nan",
            "metadata",
            "phase",
            "missing",
            "delta",
            "time",
            "extra",
        ):
            row = example()
            item = row["cases"]["checkpoint"]["pairs"][-1]
            if field in ("exact", "warmup", "rng_equal"):
                item[field] = not item[field]
            elif field == "order":
                item["order"].reverse()
            elif field == "nan":
                item["wall_ms"]["ordered"] = float("nan")
            elif field == "metadata":
                row["build"]["strided"]["threads"] = 256
            elif field == "phase":
                row["checks"]["calls"]["checkpoint"] = 1
            elif field == "missing":
                del row["cases"]["operator"]
            elif field == "delta":
                row["projected_ms_per_update"]["strided"]["wall_ms"] = 99
            elif field == "time":
                item["forward_ms"]["packed"] -= 0.1
            else:
                row["unchecked"] = 1
            with self.assertRaises(ValueError, msg=field):
                probe.validate(row)
        with self.assertRaises(ValueError):
            probe.validate(example(), 384)

    def test_mismatch_has_no_timing(self):
        failure = dict(phase="plain", arm="strided", mismatched_elements=10)
        row = probe.receipt(build(), failure=failure)
        probe.validate(row)
        self.assertFalse(row["speed_credit"])
        for k in ("cases", "eligible", "projected_ms_per_update"):
            with self.assertRaises(ValueError):
                probe.validate(dict(row, **{k: {}}))
        for bad in (0, 32 * 16 * 768**2 + 1, True, "1"):
            failure["mismatched_elements"] = bad
            with self.assertRaises(ValueError):
                probe.validate(row)


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class FixtureTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.meta = probe.layout.metadata(13, False)
        self.data = probe.layout.fixture(self.meta)
        self.original = probe.adds.block
        self.orders = probe.adds.ORDERS
        self.assertEqual(self.original, probe.REFERENCE)
        self.fail = None

        def forward(scores, mask, bias):
            if self.fail == "rounding":
                return torch.softmax(scores + (mask + bias), dim=-1)
            return torch.softmax((scores + mask) + bias, dim=-1)

        def backward(prob, dy):
            dx = torch.ops.aten._softmax_backward_data.default(dy, prob, -1, prob.dtype)
            if self.fail == "gradient":
                dx[..., 0] = dx[..., 0] + 1.0
            return dx

        self.enterContext(patch.object(probe.bias_softmax, "_forward", forward))
        self.enterContext(patch.object(probe.bias_softmax, "_backward", backward))

    def test_parity(self):
        import torch

        original = torch.get_rng_state()
        self.assertIsNone(probe.screen(self.data, self.meta, False, build()))
        self.assertTrue(torch.equal(original, torch.get_rng_state()))

    def test_fail_fast(self):
        with patch.object(probe.adds, "measure") as measure:
            for self.fail, phase in (
                ("rounding", "rounding"),
                ("gradient", "operator"),
            ):
                report = probe.screen(self.data, self.meta, False, build())
                probe.validate(report)
                self.assertEqual(report["failure"]["arm"], "strided")
                self.assertEqual(report["failure"]["phase"], phase)
                self.assertNotIn("cases", report)
            measure.assert_not_called()

    def test_measured_path(self):
        """Exercise all three timing call sites with CPU events and exact data."""
        import torch

        class Event:
            cursor = 0

            def __init__(self, enable_timing):
                assert enable_timing

            def record(self):
                Event.cursor += 1
                self.stamp = Event.cursor

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return float(other.stamp - self.stamp)

        rounding = probe._rounding
        with (
            patch.object(probe, "_rounding", lambda m, a, gpu: rounding(m, a, False)),
            patch.object(probe.layout, "state", lambda _: [torch.get_rng_state()]),
            patch.object(torch.cuda, "Event", Event),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "memory_allocated", return_value=0),
            patch.object(torch.cuda, "max_memory_allocated", return_value=2**20),
        ):
            report = probe.screen(self.data, self.meta, True, build())
        probe.validate(report)
        self.assertFalse(report["speed_credit"])
        self.assertEqual(Event.cursor, 3 * 3 * 3 * 18)
        self.assertIs(probe.adds.block, self.original)
        self.assertIs(probe.adds.ORDERS, self.orders)


if __name__ == "__main__":
    unittest.main()
