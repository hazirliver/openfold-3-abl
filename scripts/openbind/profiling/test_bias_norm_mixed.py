"""Check the mixed native route without importing CUDA dependencies."""

import inspect
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import bias_norm_mixed as probe
from scripts.openbind.profiling.test_bias_norm_probe import example

try:
    import torch
except ImportError:
    torch = None


class Receipt(unittest.TestCase):
    def test_changed_evidence(self):
        data = example()
        with self.assertRaises(ValueError):
            probe.validate(data, data["job_id"])
        data.update(experiment=probe.NAME, manifest_sha256=probe.MANIFEST)
        self.assertIs(probe.validate(data, data["job_id"]), data)
        for field, bad in [
            ("job_id", 9690),
            ("manifest_sha256", "f" * 64),
            ("experiment", "bias-norm"),
        ]:
            with self.assertRaises(ValueError):
                probe.validate(data | {field: bad}, data["job_id"])
        data["records"][0]["projected_wins"] -= 1
        with self.assertRaises(ValueError):
            probe.validate(data, data["job_id"])

    def test_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = probe.stage(Path(tmp) / "source")
            source = (folder / "bias_norm_probe.py").read_text()
            self.assertIn(inspect.getsource(probe.mixed_norm), source)
            self.assertIn("**measure(case, mixed_norm)", source)
            self.assertNotIn("import pair_norm_grad", source)
            probe.launch(folder, "worker-2", False)
            with self.assertRaises(ValueError):
                probe.launch(folder, "worker-11", False)


@unittest.skipUnless(torch, "PyTorch unavailable")
class Mixed(unittest.TestCase):
    def test_stats_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            for seed in (1, 43, 218):
                torch.manual_seed(seed)
                x = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16, requires_grad=True)
                w, b = [torch.randn(128, requires_grad=True) for _ in range(2)]
                dy = torch.randn_like(x)
                state = torch.random.get_rng_state()
                expected = torch.native_layer_norm(x, (128,), w, b, 1e-5)[0]
                _, mean, rstd = torch.native_layer_norm(x.float(), (128,), w, b, 1e-5)
                target = torch.ops.aten.native_layer_norm_backward.default(
                    dy.float(), x.float(), (128,), mean, rstd, w, b, (True, True, True)
                )
                with torch.amp.autocast("cpu"):
                    y = probe.mixed_norm(x, w, b, 1e-5)
                    self.assertTrue(torch.equal(y, expected))
                actual = torch.autograd.grad(y, (x, w, b), dy)
                for a, t in zip(actual, target, strict=True):
                    self.assertTrue(torch.equal(a, t.to(a.dtype)))
                stock = torch.nn.functional.layer_norm(x.float(), (128,), w, b, 1e-5)
                native = torch.autograd.grad(stock, (x, w, b), dy.float())
                for a, t in zip(actual, native, strict=True):
                    self.assertTrue(torch.equal(a, t))
                self.assertTrue(all(t.grad is None for t in (x, w, b)))
                with torch.no_grad():
                    self.assertTrue(torch.equal(y, probe.mixed_norm(x, w, b, 1e-5)))
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_storage(self):
        with self.assertRaises(ValueError):
            probe.mixed_norm(
                torch.zeros(1, 1, 1, 128), torch.ones(128), torch.zeros(128), 1e-5
            )
