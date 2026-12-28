"""Exercise the pair normalization replay on CPU with a synthetic event clock."""

import importlib.util
import json
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch") is not None:
    import torch

    from scripts.openbind.profiling import check_pair_norm as replay
else:
    torch = None


class Event:
    tick = 0

    def __init__(self, *, enable_timing):
        if not enable_timing:
            raise ValueError("Missing event timing")

    def record(self):
        Event.tick += 1
        self.tick = Event.tick

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return end.tick - self.tick


@unittest.skipIf(torch is None, "Requires PyTorch")
class PairNormTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(43)
        self.enterContext(patch.object(torch.cuda, "Event", Event))
        x = torch.randn(1, 5, 5, 128)
        weight = torch.randn(128, requires_grad=True)
        bias = torch.randn(128, requires_grad=True)
        grad = torch.randn_like(x) * 1e-5
        kwargs = dict(input=x, normalized_shape=(128,), weight=weight, bias=bias)
        self.case = dict(
            args=(),
            kwargs=kwargs,
            output=torch.nn.functional.layer_norm(**kwargs).detach(),
            grad=grad,
            label="layer_norm",
            step=236,
            amp=False,
        )
        self.enterContext(patch.dict(replay.GRAD_NORMS, {5: grad.norm().item()}))

    def test_both_layouts_and_timing(self):
        case = replay.unpack(self.case)
        for transposed in (False, True):
            row = replay.run(case, replay.native, transposed)
            self.assertEqual(row["capture_input_grad"], 0)
            self.assertEqual(row["transposed"], int(transposed))
            self.assertEqual(row["shape"], [1, 5, 5, 128])
            self.assertEqual(row["stride"], row["grad_stride"])
            self.assertEqual(row["stride"][1], 128 if transposed else 640)
            self.assertEqual(row["warmup"], 4)
            self.assertEqual(row["pairs"], 20)
            self.assertEqual([s["first"] for s in row["samples"]], [0, 1] * 10)
            self.assertEqual(row["median_paired_speedup"], 1)
            for arm in replay.ARMS:
                self.assertEqual(
                    row["medians"][arm],
                    dict(forward_ms=1, backward_ms=1, total_ms=2),
                )
            for field in ("max_abs", "relative_l2"):
                self.assertEqual(row[field], dict.fromkeys(replay.FIELDS, 0))
            json.dumps(row, allow_nan=False)
        self.assertFalse(case.x.requires_grad)

    def test_bf16_public_boundaries(self):
        def direct(x, weight, bias, eps):
            self.assertEqual(x.dtype, torch.bfloat16)
            self.assertEqual(weight.dtype, torch.float32)
            return replay.native(x.float(), weight, bias, eps).bfloat16()

        case = replay.unpack(self.case)
        for swap, contiguous in ((False, False), (True, False), (True, True)):
            row = replay.run(case, direct, swap, contiguous, cast_control=replay.native)
            self.assertEqual(row["bitwise"], dict.fromkeys(replay.FIELDS, 1))
            self.assertEqual(row["public_bf16"], 1)
            self.assertEqual((row["input_roundtrip"], row["grad_roundtrip"]), (0, 0))
            self.assertEqual(row["no_grad_exact"], 1)
            self.assertEqual(row["repeat_exact"], {"cast": 1, "direct": 1})
            self.assertEqual(row["medians"]["cast"]["no_grad_ms"], 1)
            self.assertEqual(row["relative_l2"], dict.fromkeys(replay.FIELDS, 0))
            rounded = case._replace(
                x=case.x.bfloat16().float(), grad=case.grad.bfloat16().float()
            )
            row = replay.run(rounded, direct, swap, contiguous, direct_control=direct)
            self.assertTrue(row["within_tolerance"])
            self.assertEqual(row["repeat_exact"], {"direct": 1, "grad": 1})
        with self.assertRaisesRegex(ValueError, "BF16 capture conversion"):
            replay.run(case, direct, False, direct_control=direct)

    def test_finite_drift_reported_per_gradient(self):
        def scaled(*args):
            return 2 * replay.native(*args)

        row = replay.run(replay.unpack(self.case), scaled, True)
        for name in replay.FIELDS:
            self.assertAlmostEqual(row["relative_l2"][name], 1)
            self.assertGreater(row["max_abs"][name], 0)

    def test_transposed_input_with_contiguous_incoming_gradient(self):
        case = replay.unpack(self.case)
        original = torch.autograd.grad
        expected = case.grad.transpose(-2, -3)

        def checked(y, inputs, grad):
            self.assertTrue(grad.is_contiguous())
            self.assertTrue(torch.equal(grad, expected))
            return original(y, inputs, grad)

        with patch.object(torch.autograd, "grad", checked):
            row = replay.run(case, replay.native, True, contiguous_grad=True)
        self.assertEqual(row["stride"][1:3], [128, 640])
        self.assertEqual(row["grad_stride"][1:3], [640, 128])
        self.assertEqual(row["max_abs"], dict.fromkeys(replay.FIELDS, 0))

    def test_capture_guard(self):
        for changes in (
            dict(label="other"),
            dict(step=237),
            dict(amp=True),
            dict(output=self.case["output"] + 1),
            dict(grad=self.case["grad"] * 2),
            dict(grad=self.case["grad"].half()),
            dict(grad=self.case["grad"][:, :-1]),
            dict(grad=self.case["grad"] * float("nan")),
            dict(kwargs=dict(self.case["kwargs"], eps=0.1)),
        ):
            with self.subTest(field=list(changes)), self.assertRaises(ValueError):
                replay.unpack(self.case | changes)

    def test_rejects_rng_change_mutation_and_drift_between_pairs(self):
        case = replay.unpack(self.case)

        def random(*args):
            torch.randn(1)
            return replay.native(*args)

        def corrupt(*args):
            case.grad.zero_()
            return replay.native(*args)

        calls = 0

        def drift(*args):
            nonlocal calls
            calls += 1
            return replay.native(*args) + int(calls == 15)

        for fn, reason in (
            (random, "RNG changed"),
            (drift, "Non-repeatable"),
            (corrupt, "Modified capture"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                replay.run(case, fn, False)


if __name__ == "__main__":
    unittest.main()
