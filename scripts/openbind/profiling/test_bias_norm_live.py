"""Detached live hook and checkpoint replay on a small synthetic CPU graph."""

import unittest
from functools import partial

from scripts.openbind.profiling import bias_norm_live as trial

try:
    import torch
    from torch.utils.checkpoint import checkpoint
except ImportError:
    torch = None


def fixture(n=1):
    return dict(
        crop=768,
        sites=48,
        device="cuda",
        recycles=n,
        **trial.counts(n),
        passed=True,
        different=dict.fromkeys(trial.LIMITS, 0),
        relative_l2=dict.fromkeys(trial.LIMITS, 0.0),
        max_abs=dict.fromkeys(trial.LIMITS, 0.0),
    )


class Evidence(unittest.TestCase):
    def test_legal(self):
        for n in range(4):
            row = fixture(n)
            self.assertIs(trial.validate(row), row)
            for key in trial.counts(n):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    trial.validate(row | {key: row[key] + 1})

    def test_rejects(self):
        for key in trial.LIMITS:
            row = fixture()
            row["different"][key] = 1
            row["max_abs"][key] = 1e-6
            row["relative_l2"][key] = trial.LIMITS[key] * 1.2
            with self.assertRaises(ValueError):
                trial.validate(row)
            row["passed"] = False
            self.assertIs(trial.validate(row), row)
            row["max_abs"][key] = float("inf")
            with self.assertRaises(ValueError):
                trial.validate(row)


@unittest.skipUnless(torch, "PyTorch unavailable")
class Graph(unittest.TestCase):
    def run_probe(self, candidate, cycles=1):
        class Layer(torch.nn.LayerNorm):
            def forward(self, x):
                return trial.stock(x, self.weight, self.bias)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(104)
            layers = torch.nn.ModuleList([Layer(128) for _ in range(2)])

            def model(x):
                for layer in layers:

                    def block(value, norm=layer):
                        return torch.nn.functional.silu(norm(value)) + value

                    x = checkpoint(block, x, use_reentrant=False)
                return x

            x = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            inputs = [x, *layers.parameters()]
            y = model(x)
            ref = torch.autograd.grad(y, inputs, dy)
            tracker = trial.Tracker(candidate, x.device, sites=2, size=8)
            for i, layer in enumerate(layers):
                handle = layer.register_forward_hook(partial(tracker.observe, i))
                tracker.handles.append(handle)
            with torch.no_grad():
                for _ in range(cycles):
                    model(x)
            try:
                observed = model(x)
                actual = torch.autograd.grad(observed, inputs, dy)
                report = tracker.close()
            finally:
                tracker.remove()
            self.assertTrue(torch.equal(y, observed))
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(ref, actual, strict=True))
            )
            self.assertTrue(all(x.grad is None for x in inputs))
            self.assertTrue(all(not layer._forward_hooks for layer in layers))
            return report

    def test_checkpoint(self):
        for cycles in (0, 3):
            result = self.run_probe(trial.stock, cycles)
            self.assertTrue(result["passed"])
            self.assertEqual(result["backward"], 2)
            self.assertEqual(result["recompute"], 2)
            self.assertEqual(result["no_grad"], cycles * 2)
            self.assertEqual(result["rng_checks"], (cycles + 3) * 2)

    def test_bad_candidate_never_changes_training(self):
        def changed(x, w, b):
            return trial.stock(x, w, b) * 2

        row = self.run_probe(changed)
        self.assertFalse(row["passed"])
        self.assertEqual(row["different"], dict(output=6, input=2, weight=2, bias=2))

    def test_rng_guard(self):
        def random(x, w, b):
            torch.rand(1)
            return trial.stock(x, w, b)

        with self.assertRaisesRegex(ValueError, "RNG"):
            self.run_probe(random)
