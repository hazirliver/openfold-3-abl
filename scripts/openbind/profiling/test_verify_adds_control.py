"""CPU reproducer for the difference between live and disabled backward AMP."""

import hashlib
import json
import unittest
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_verify_bias_adds as fixture
from scripts.openbind.profiling import verify_adds_control as control


def example(rank=0, step=201):
    rotating = 2 + ((step - 201) * 8 + rank) % 23
    hooks = {
        name: [
            dict(position=i, enabled=1, dtype=2, grad_enabled=0, in_backward=1)
            for i in (rotating, 1)
        ]
        for name in ("upstream", "q")
    }
    comparisons = {
        pair: {
            field: dict(
                bits=0,
                values=0,
                sign_zeros=0,
                nonfinite=0,
                stride_mismatches=0,
                exact=2,
                undefined_l2=0,
                relative_l2=0.0,
                max_abs=0.0,
            )
            for field in ("logits", "output", "q", "k", "v", "bias", "scores")
        }
        for pair in ("stock_live", "fused_stock", "fused_live", "disabled_live")
    }
    return dict(
        version=1,
        crop=768,
        rank=rank,
        step=step,
        first=1,
        rotating=rotating,
        forward=24,
        recompute=24,
        sampled=2,
        rng_checks=2,
        valid_upstream=2,
        hooks=hooks,
        comparisons=comparisons,
        peak_allocated_bytes=57 * 2**30,
        eligible=1,
    )


class ReceiptTests(unittest.TestCase):
    def test_scoped_receipts(self):
        self.assertEqual(
            hashlib.sha256(Path(control.trial.__file__).read_bytes()).hexdigest(),
            control._VERIFIER,
        )
        for rank in range(8):
            for step in range(201, 206):
                row = json.loads(json.dumps(example(rank, step)))
                self.assertIs(control.validate(row, rank=rank, step=step), row)
                self.assertIs(control.validate(row), row)
        for bad in (dict(crop=384), dict(step=202), dict(rank=1), dict(rank=False)):
            with self.assertRaises(ValueError):
                control.validate(example(), **bad)
        for key in example():
            with self.assertRaises(ValueError):
                control.validate(dict(example(), **{key: True}))

    def test_report_even_if_mismatched(self):
        for pair in control.PAIRS:
            row = example()
            row["comparisons"][pair]["q"].update(bits=1, sign_zeros=1, exact=1)
            if pair != "disabled_live":
                with self.assertRaises(ValueError):
                    control.validate(row)
                row["eligible"] = 0
            self.assertIs(control.validate(row), row)
        row = example()
        row["hooks"]["q"][0]["enabled"] = 0
        with self.assertRaises(ValueError):
            control.validate(row)
        row["eligible"] = 0
        self.assertIs(control.validate(row), row)

    def test_corrupt_receipts(self):
        for bad in (
            dict(enabled=2),
            dict(dtype=0),
            dict(grad_enabled=1),
            dict(in_backward=0),
            dict(position=1),
            dict(other=0),
        ):
            row = example()
            row["hooks"]["upstream"][0].update(bad)
            with self.assertRaises(ValueError):
                control.validate(row)
        for bad in (
            dict(bits=True),
            dict(bits=-1),
            dict(bits=1),
            dict(values=1),
            dict(sign_zeros=2),
            dict(nonfinite=1),
            dict(exact=1),
            dict(stride_mismatches=3),
            dict(unknown=0),
            dict(max_abs=float("nan")),
            dict(relative_l2=float("inf")),
            dict(undefined_l2=1),
        ):
            row = example()
            row["comparisons"]["disabled_live"]["q"].update(bad)
            with self.assertRaises(ValueError):
                control.validate(row)
        row = example()
        del row["comparisons"]["fused_live"]["logits"]
        with self.assertRaises(ValueError):
            control.validate(row)


@unittest.skipUnless(find_spec("torch"), "Needs PyTorch")
class ControlTests(unittest.TestCase):
    setUp = fixture.CaptureTests.setUp
    attention = fixture.CaptureTests.attention

    def tracker(self):
        base = control.trial._Tracker(self.module, self.torch.device("cpu"), 2, 203)
        tracker = control._Control(base)
        self.addCleanup(tracker.remove)
        return tracker

    def backward(self, amp, n=24):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        ys = tuple(
            checkpoint(self.attention, *self.inputs, use_reentrant=False)
            for _ in range(n)
        )
        with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
            return torch.autograd.grad(ys, self.inputs, (self.dy,) * n)

    def test_replay_live_autocast_and_dispatch(self):
        torch = self.torch
        visits = []

        @wraps(self.original)
        def counted(*a, **kw):
            visits.append(1)
            return self.original(*a, **kw)

        for amp in (True, False):
            expected = self.backward(amp)
            initial = torch.get_rng_state()
            with patch.object(self.module, "_attention", counted):
                visits.clear()
                tracker = self.tracker()
                actual = self.backward(amp)
                with patch.object(
                    control.trial.adds, "_ordered", wraps=control.trial.adds._ordered
                ) as op:
                    row = tracker.close()
                self.assertEqual(op.call_count, 2)
                self.assertIs(self.module._attention, counted)
                self.assertEqual(len(visits), 48)
            self.assertTrue(torch.equal(torch.get_rng_state(), initial))
            for a, b in zip(expected, actual, strict=True):
                control.trial._equal(a, b, "training gradients")
            self.assertEqual(row["eligible"], 1)
            self.assertIs(control.validate(row, rank=2, step=203), row)
            self.assertIs(self.module.softmax_no_cast, self.softmax)
            self.assertFalse(tracker.tracker.samples or tracker.tracker.handles)
            for records in row["hooks"].values():
                self.assertEqual([r["position"] for r in records], [20, 1])
                self.assertEqual([r["enabled"] for r in records], [int(amp)] * 2)
                self.assertEqual([r["dtype"] for r in records], [2, 2])
            disabled = row["comparisons"]["disabled_live"]
            self.assertEqual(disabled["logits"]["exact"], 2)
            self.assertEqual(disabled["output"]["exact"], 2)
            for field in ("q", "k", "v", "scores", "bias"):
                self.assertEqual(disabled[field]["relative_l2"] > 0, amp)
                self.assertEqual(disabled[field]["values"] > 0, amp)

    def test_live_and_fused_corruption_do_not_grant_timing(self):
        tracker = self.tracker()
        self.backward(True)
        tracker.tracker.samples[1].grads["q"].zero_()
        row = tracker.close()
        self.assertEqual(row["eligible"], 0)
        self.assertEqual(row["comparisons"]["stock_live"]["q"]["undefined_l2"], 1)
        self.assertEqual(row["comparisons"]["fused_live"]["q"]["exact"], 1)
        self.assertEqual(row["comparisons"]["fused_stock"]["q"]["exact"], 2)
        tracker = self.tracker()
        self.backward(True)
        op = control.trial.adds._ordered
        with patch.object(
            control.trial.adds, "_ordered", side_effect=lambda *args: op(*args).neg()
        ):
            row = tracker.close()
        self.assertEqual(row["eligible"], 0)
        self.assertEqual(row["comparisons"]["stock_live"]["logits"]["exact"], 2)
        self.assertGreater(row["comparisons"]["fused_stock"]["logits"]["max_abs"], 0.0)
        self.assertGreater(
            row["comparisons"]["fused_live"]["output"]["relative_l2"], 0.0
        )
        json.dumps(row, allow_nan=False)

    def test_signed_zero_nonfinite_and_strides(self):
        torch = self.torch
        ref = torch.tensor([[-0.0, 1.0, 0.0, float("nan"), float("inf")]])
        other = torch.tensor([[0.0, 2.0, 0.0, float("nan"), 0.0]])
        m = control._difference(ref, other)
        self.assertEqual(
            m,
            dict(
                bits=3,
                values=1,
                sign_zeros=1,
                nonfinite=2,
                stride_mismatches=0,
                exact=0,
                undefined_l2=0,
                relative_l2=1.0,
                max_abs=1.0,
            ),
        )
        control._valid_metric(m, 5)
        x = torch.ones(5, 5)
        self.assertEqual(control._difference(x, x.T)["stride_mismatches"], 1)
        self.assertEqual(control._difference(x, x.T)["exact"], 0)
        self.assertEqual(control._difference(ref, ref)["nonfinite"], 2)

    def test_cleanup(self):
        with self.assertRaises(ValueError):
            control.install(SimpleNamespace(training=False), rank=0, step=201)
        tracker = self.tracker()
        self.backward(True, n=23)
        with self.assertRaises(ValueError):
            tracker.close()
        self.assertIs(self.module._attention, self.original)
        tracker = self.tracker()
        self.attention(*self.inputs)
        tracker.remove()
        tracker.remove()
        self.assertIs(self.module._attention, self.original)
        self.assertFalse(tracker.tracker.handles or tracker.tracker.samples)
