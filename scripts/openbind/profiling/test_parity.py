import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from scripts.openbind.profiling.parity import compare_calls


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class ParityTest(unittest.TestCase):
    def test_gradients(self):
        inputs = {
            "x": torch.tensor([1.0, 2.0], requires_grad=True),
            "bias": torch.tensor(0.0, requires_grad=True),
        }
        grad = torch.tensor([1.0, 2.0])

        def ref(x, bias):
            return x + bias

        def wrong(x, bias):
            return x + 2 * bias

        result = compare_calls(ref, wrong, inputs, grad)
        self.assertEqual(result["candidate"]["output"]["max_abs"], 0.0)
        self.assertEqual(result["candidate"]["d_bias"]["relative_l2"], 1.0)
        limits = {
            name: dict(max_abs=0.0, relative_l2=0.0) for name in result["reference"]
        }
        compare_calls(ref, ref, inputs, grad, limits=limits)
        with self.assertRaisesRegex(ValueError, "d_bias"):
            compare_calls(ref, wrong, inputs, grad, limits=limits)
        with self.assertRaises(RuntimeError):
            compare_calls(ref, lambda x, bias: x, inputs, grad)
        with self.assertRaises(ValueError):
            compare_calls(ref, lambda x, bias: (x + bias) * float("nan"), inputs, grad)
