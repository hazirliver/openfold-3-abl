"""Check the isolated shared-bias copy using metadata and small CPU tensors."""

import importlib.util
import subprocess
import unittest
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

if importlib.util.find_spec("torch"):
    import torch
    from torch.utils.checkpoint import checkpoint

    from openfold3.core.model.primitives import attention as stock
    from scripts.openbind.profiling.check_bias_layout import metadata
else:
    torch = None


def candidate():
    here = Path(__file__).resolve()
    source = here.parents[3] / "openfold3/core/model/primitives/attention.py"
    code = subprocess.check_output(
        [
            "patch",
            "--silent",
            "--batch",
            "--fuzz=0",
            "--reject-file=-",
            "-o",
            "-",
            str(source),
        ],
        input=here.with_name("bias-copy.patch").read_bytes(),
    )
    module = ModuleType("bias_copy_candidate")
    exec(compile(code, "bias-copy.patch", "exec"), vars(module))
    return module


def layouts(n=768):
    """Use the probe shapes and strides without allocating a score matrix."""
    spec = metadata(n)["layout"]

    def view(name):
        stride = spec[name + "_stride"]
        if name == "bias":
            stride = stride["strided"]
        return torch.empty_strided(
            spec[name + "_shape"], stride, device="meta", requires_grad=True
        )

    mask = torch.empty(spec["mask_shape"], device="meta")
    return view("scores"), view("bias"), mask, view("qkv"), view("qkv"), view("qkv")


@unittest.skipIf(torch is None, "Needs the training environment")
class BiasCopyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = candidate()

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message=".*CUDA is not available.*")

    def test_metadata_only(self):
        accepts = self.module._shared_bias_layout
        scores, bias, mask, q, k, v = args = layouts()
        self.assertFalse(accepts(*args))
        # Model CUDA residency on meta. No shape, dtype or stride is mocked.
        with patch.object(torch.Tensor, "is_cuda", property(lambda t: t.is_meta)):
            self.assertTrue(accepts(*args))
            arbitrary = [
                t.as_strided(
                    t.shape,
                    [
                        0 if n == 1 else s
                        for n, s in zip(t.shape, t.stride(), strict=True)
                    ],
                )
                for t in args
            ]
            self.assertTrue(accepts(*arbitrary))
            copied = self.module._contiguous_shared_bias(arbitrary[1])
            self.assertTrue(copied.is_contiguous())
            self.assertEqual(copied.shape, (1, 1, 16, 768, 768))
            self.assertEqual(copied.numel() * copied.element_size(), 36 * 2**20)
            for n in (384, 640):
                self.assertFalse(accepts(*layouts(n)))
            for index, invalid in (
                (0, scores.transpose(-1, -2)),
                (0, scores.detach()),
                (0, scores[:, :1]),
                (1, bias.contiguous()),
                (1, bias.detach()),
                (1, bias.transpose(-1, -2)),
                (1, bias.expand_as(scores)),
                (2, mask.expand_as(scores)),
                (2, torch.empty(mask.shape, device="cpu")),
                (3, q.contiguous()),
                (4, k[..., :32]),
                (5, v[..., ::2]),
                *((i, t.bfloat16()) for i, t in enumerate(args)),
            ):
                with self.subTest(index=index):
                    changed = list(args)
                    changed[index] = invalid
                    self.assertFalse(accepts(*changed))

    def test_training_copy_and_checkpoint(self):
        native = stock.Attention(8, 8, 8, 4, 2)
        modified = self.module.Attention(8, 8, 8, 4, 2)
        # Replace zero-initialized projections so gradients test real values.
        with torch.no_grad():
            for parameter in native.parameters():
                parameter.uniform_(-0.2, 0.2)
        modified.load_state_dict(native.state_dict(), strict=True)
        x = torch.randn(1, 3, 5, 8, requires_grad=True)
        z = torch.randn(1, 1, 5, 5, 2, requires_grad=True)
        dy = torch.randn_like(x)
        mask = torch.tensor([0.0, 0.0, 0.0, 0.0, -1e9]).view(1, 1, 1, 1, 5)
        bias = z.permute(0, 1, 4, 2, 3)
        saved = [t.detach().clone() for t in (x, z, mask, dy)]
        rng = torch.get_rng_state()

        def run(layer, high):
            def forward(a, b):
                return layer(a, a, biases=[mask, b], use_high_precision=high)

            out = checkpoint(forward, x, bias, use_reentrant=False)
            grads = torch.autograd.grad(out, (x, z, *layer.parameters()), dy)
            return out.detach(), *grads

        for high in (True, False):
            expected = run(native, high)
            self.assertGreater(expected[2].abs().max().item(), 0)
            with (
                patch.object(self.module, "_shared_bias_layout", return_value=True),
                patch.object(
                    self.module,
                    "_contiguous_shared_bias",
                    wraps=self.module._contiguous_shared_bias,
                ) as dispatch,
                patch.object(
                    self.module, "_copy_bias", wraps=self.module._copy_bias
                ) as copy,
            ):
                actual = run(modified, high)
            self.assertEqual(dispatch.call_count, 2)
            self.assertEqual(copy.call_count, 2)
            for call in copy.call_args_list:
                self.assertEqual(call.args[0].shape, bias.shape)
                self.assertFalse(call.args[0].is_contiguous())
            for a, b in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(a, b))
            for original, current in zip(saved, (x, z, mask, dy), strict=True):
                self.assertTrue(torch.equal(original, current))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_fallbacks(self):
        layer = self.module.Attention(8, 8, 8, 4, 2)
        x = torch.randn(1, 3, 5, 8, requires_grad=True)
        mask = torch.zeros(1, 1, 1, 1, 5)
        bias = torch.randn(1, 1, 5, 5, 2).permute(0, 1, 4, 2, 3)
        biases = [mask, bias]
        with patch.object(self.module, "_contiguous_shared_bias") as dispatch:
            layer(x, x, biases)
            with patch.object(self.module, "_shared_bias_layout", return_value=True):
                with torch.no_grad():
                    layer(x, x, biases)
                layer(x, x, [bias])
                layer(x, x, [mask, bias, mask])
                layer.eval()(x, x, biases)
                self.module._attention(*layer._prep_qkv(x, x), biases)
            dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
