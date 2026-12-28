"""CPU tests for the isolated PairFormer transition probe."""

import importlib.util
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch") is not None:
    import torch

    from scripts.openbind.profiling import check_pair_swiglu as probe
else:
    torch = None


@unittest.skipIf(torch is None, "Requires the OF3 training environment")
class TestPairSwiGLU(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_checkpoint_dispatch_and_gradients(self):
        names = {
            "output",
            "input",
            "layer_norm.weight",
            "layer_norm.bias",
            "swiglu.linear_a.weight",
            "swiglu.linear_b.weight",
            "linear_out.weight",
        }
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                row = probe.run(16, False, dtype)
                self.assertTrue(row["simulated"])
                self.assertNotIn("samples", row)
                self.assertEqual(row["dispatch"], dict(native=0, fused=2))
                self.assertTrue(row["inputs_unchanged"])
                self.assertTrue(row["masked_zero"])
                for key in ("native_repeat_l2", "relative_l2", "max_abs"):
                    self.assertEqual(set(row[key]), names)
                self.assertTrue(row["within_tolerance"])
                self.assertEqual(row["exact"], not any(row["max_abs"].values()))

    def test_preserves_finite_errors_outside_guard(self):
        original = probe.CpuProduct.forward

        def scaled(ctx, a, b):
            return 2 * original(ctx, a, b)

        with patch.object(probe.CpuProduct, "forward", staticmethod(scaled)):
            row = probe.run(16, False, torch.float32)
        self.assertFalse(row["exact"])
        self.assertFalse(row["within_tolerance"])
        self.assertGreater(row["relative_l2"]["output"], row["limit"])

    def test_rejects_corrupted_upstream(self):
        original = probe.step

        def corrupt(layer, x, mask, upstream):
            values = original(layer, x, mask, upstream)
            upstream.zero_()
            return values

        with (
            patch.object(probe, "step", corrupt),
            self.assertRaisesRegex(ValueError, "Mutated input"),
        ):
            probe.run(16, False, torch.float32)


if __name__ == "__main__":
    unittest.main()
