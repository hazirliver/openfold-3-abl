"""Check raw timing receipts and 48-site checkpointed CPU graphs in both arms."""

import unittest
import weakref
from importlib.util import find_spec

from scripts.openbind.profiling import bias_norm_timing as timing


def proof(mode, n):
    return dict(
        recycles=n,
        no_grad=48 * n,
        forward=48,
        recompute=48,
        backward=48,
        direct=(n + 2) * 48 if mode == "direct" else 0,
        original=(n + 2) * 48 if mode == "original" else 0,
    )


def example(rank, mode):
    return [
        dict(rank=rank, step=i, proof=proof(mode, n))
        for i, n in enumerate(list(range(4)) * 50, 201)
    ]


class Receipts(unittest.TestCase):
    def test_both(self):
        for mode in ("original", "direct"):
            for rank in range(8):
                result = timing.validate(example(rank, mode), rank, mode)
                self.assertEqual(result["updates"], 200)
                self.assertEqual(result["recycles"], 300)
                self.assertEqual(result[mode], 33600)
                self.assertEqual(result["no_grad"], 14400)
                self.assertEqual(result["backward"], 9600)
                self.assertEqual(result["direct"] + result["original"], 33600)

    def test_reject(self):
        rows = example(1, "direct")
        for rank, mode in (
            (True, "direct"),
            (0, "direct"),
            (1, "original"),
            (1, "off"),
        ):
            with self.assertRaises(ValueError):
                timing.validate(rows, rank, mode)
        for invalid in (None, rows[:-1], rows[::-1], rows + rows):
            with self.assertRaises(ValueError):
                timing.validate(invalid, 1, "direct")
        for change in (
            dict(step=201.0),
            dict(rank=True),
            dict(extra=1),
            dict(proof=proof("direct", 4)),
            dict(proof=proof("original", 0)),
        ):
            with self.assertRaises(ValueError):
                timing.validate([rows[0] | change, *rows[1:]], 1, "direct")
        for key, value in proof("direct", 0).items():
            for bad in (True, value + 1):
                row = dict(rows[0], proof=proof("direct", 0) | {key: bad})
                with self.subTest(field=key), self.assertRaises(ValueError):
                    timing.validate([row, *rows[1:]], 1, "direct")

    def test_probe_pins(self):
        from scripts.openbind.profiling import bias_norm_live as live

        for field in ("PAIR", "ATTENTION", "STOCK", "BF16", "NORM", "SITES"):
            self.assertEqual(getattr(live, field), getattr(timing, field))


@unittest.skipUnless(find_spec("torch"), "requires CPU PyTorch")
class Checkpoint(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(314)
        self.log = dict.fromkeys(timing.MODES, 0)
        log = self.log

        class Norm(torch.nn.LayerNorm):
            def forward(self, x):
                log["original"] += 1
                return super().forward(x.float()).bfloat16()

        def direct(x, w, b, eps):
            log["direct"] += 1
            return torch.nn.functional.layer_norm(
                x.float(), (128,), w, b, eps
            ).bfloat16()

        self.layers = torch.nn.ModuleList([Norm(128) for _ in range(48)])
        self.direct = direct
        self.x = torch.randn(1, 3, 3, 128, dtype=torch.bfloat16, requires_grad=True)
        self.dy = torch.randn_like(self.x)

    def bind(self, mode):
        tracker = timing._Timing(mode, self.direct, self.x.device, 3)
        self.addCleanup(tracker.remove)
        for i, norm in enumerate(self.layers):
            tracker.bind(i, norm)
        return tracker

    def model(self):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch

        def block(x, layer):
            return torch.nn.functional.silu(layer(x)) + x

        out = self.x
        for layer in self.layers:
            out = checkpoint(block, out, layer, use_reentrant=False)
        return out

    def test_checkpoint_and_gradients(self):
        torch = self.torch
        inputs = [self.x, *self.layers.parameters()]
        reference = self.model()
        expected = torch.autograd.grad(reference, inputs, self.dy)
        for mode in timing.MODES:
            tracker = self.bind(mode)
            for recycles in (0, 3):
                self.log.update(original=0, direct=0)
                with torch.no_grad():
                    for _ in range(recycles):
                        self.model()
                y = self.model()
                actual = torch.autograd.grad(y, inputs, self.dy)
                self.assertTrue(torch.equal(y, reference))
                self.assertTrue(
                    all(
                        torch.equal(a, b) for a, b in zip(expected, actual, strict=True)
                    )
                )
                self.assertTrue(all(t.grad is None for t in inputs))
                wanted = proof(mode, recycles)
                self.assertEqual(self.log, {k: wanted[k] for k in timing.MODES})
                ref = weakref.ref(y)
                del y
                self.assertIsNone(ref())
                with self.assertRaises(ValueError):
                    tracker.receipt(1)
                self.assertEqual(tracker.receipt(recycles), wanted)
                self.assertFalse(tracker.handles)
            with self.assertRaises(ValueError):
                tracker.close()
            self.assertTrue(all("forward" not in vars(layer) for layer in self.layers))

    def test_missing_backward_and_abort_cleanup(self):
        torch = self.torch
        tracker = self.bind("direct")
        y = self.model()
        with self.assertRaises(ValueError):
            tracker.receipt(0)
        tracker.remove()
        self.assertFalse(tracker.handles)
        self.assertTrue(all("forward" not in vars(layer) for layer in self.layers))
        # A restored instance has no stale output hook, even on the previous graph.
        self.assertEqual(torch.autograd.grad(y, self.x, self.dy)[0].shape, self.x.shape)

    def test_reject_wrong_input_upstream_and_duplicate_visit(self):
        tracker = self.bind("original")
        layer = self.layers[0]
        with self.assertRaises(ValueError):
            tracker.bind(0, layer)
        with self.assertRaises(ValueError):
            layer(self.x.float())
        y = layer(self.x)
        with self.assertRaises(ValueError):
            layer(self.x)
        with self.assertRaises(ValueError):
            y.backward(self.dy.transpose(1, 2))
        with self.assertRaises(ValueError):
            tracker.receipt(0)


if __name__ == "__main__":
    unittest.main()
