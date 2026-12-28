"""Standalone integer receipts and tiny CPU exercises of the unmodified patch."""

import unittest
import warnings
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import zip_reuse_check as check


def example(rank=0, step=201):
    return dict(
        version=1,
        crop=384,
        rank=rank,
        step=step,
        atoms=19,
        calls=1,
        chunk_size=2,
        live_chunks=16,
        stock_chunks=16,
        chunks=16,
        live_recomputations=16,
        stock_recomputations=16,
        recomputations=16,
        preparations=1,
        upstream=1,
        fp32_autocast=0,
        backward_autocast=0,
        backward_fp32=0,
        live_gradients=16,
        loss_elements=32,
        gradient_elements=32 * 19 * 3,
        rng_equal=1,
        exact=1,
    )


class ReceiptTests(unittest.TestCase):
    def test_five_steps(self):
        for rank in range(8):
            for step in range(201, 206):
                row = example(rank, step)
                self.assertIs(check.validate(row, rank=rank, step=step), row)
                self.assertIs(check.validate(row), row)

    def test_reject(self):
        row = example()
        for k, v in row.items():
            for bad in (False, float(v), -1):
                with self.subTest(key=k, bad=bad), self.assertRaises(ValueError):
                    check.validate(row | {k: bad})
            with self.assertRaises(ValueError):
                check.validate({key: val for key, val in row.items() if k != key})
        for bad in (
            dict(extra=1),
            dict(rank=8),
            dict(step=206),
            dict(atoms=18),
            dict(stock_chunks=15),
            dict(preparations=16),
            dict(live_gradients=15),
            dict(backward_autocast=2),
            dict(rng_equal=0),
            dict(exact=0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.validate(row | bad)
        for bad in (dict(rank=True), dict(rank=1), dict(step=202), dict(step=201.0)):
            with self.assertRaises(ValueError):
                check.validate(row, **bad)


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "gemmi", "triton")),
    "needs the project runtime",
)
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from scripts.openbind.profiling import check_loss_reuse as probe

        cls.torch = torch
        cls.probe = probe
        cls.stock = probe.stock
        cls.reuse = probe.candidate()
        # Avoid excessive thread creation for tiny CPU kernels.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        t = self.torch
        self.addCleanup(t.set_rng_state, t.get_rng_state())
        t.default_generator.manual_seed(42)
        self.x, self.kw = self.probe.fixture(19, "cpu")
        # A tiny valid extent inside the full padded token dimension.
        for k in check._FEATURES:
            batch = self.kw["batch"]
            batch[k] = t.nn.functional.pad(batch[k], (0, 365))
        self.kw["loss_token_mask"] = t.nn.functional.pad(
            self.kw["loss_token_mask"], (0, 365)
        )
        self.dy = t.linspace(-0.25, 0.75, 32)[None, :]
        self.original = self.stock.run_low_mem_loss_fn
        self.checkpoint = self.stock.checkpoint_section
        self.prepare = self.reuse._prepare_lddt_reuse

    def tearDown(self):
        self.assertIs(self.stock.run_low_mem_loss_fn, self.original)
        self.assertIs(self.stock.checkpoint_section, self.checkpoint)
        self.assertIs(self.reuse._prepare_lddt_reuse, self.prepare)

    def install(self):
        tracker = check.install(self.stock, self.reuse, rank=3, step=202)
        self.addCleanup(tracker.remove)
        return tracker

    def loss(self, chunk=2):
        return self.stock.run_low_mem_loss_fn(
            loss_fn=self.stock.smooth_lddt_loss,
            x=self.x,
            kwargs=self.kw,
            chunk_size=chunk,
        )

    def test_real_upstream_and_shared_branch(self):
        t = self.torch
        rng = check._rng(self.x.device)

        def objective():
            extra = self.stock.run_low_mem_loss_fn(
                lambda x: x.square().mean(dim=(-1, -2)), self.x, {}, 2
            )
            return extra + self.loss()

        baseline = objective()
        (expected,) = t.autograd.grad(baseline, self.x, self.dy)
        tracker = self.install()
        actual = objective()
        actual.backward(self.dy)
        self.probe.same(self.dy, tracker.dy)
        with t.no_grad():
            self.assertEqual(tracker.close(), example(3, 202))
        self.probe.same(baseline, actual)
        self.probe.same(expected, self.x.grad)
        self.assertEqual(check._rng(self.x.device), rng)
        with self.assertRaises(ValueError):
            tracker.close()
        tracker.remove()

    def test_autocast_and_masked_zero_gradient(self):
        t = self.torch
        self.kw["loss_token_mask"].zero_()
        tracker = self.install()
        with t.autocast("cpu", dtype=t.bfloat16):
            with t.autocast("cpu", enabled=False):
                result = self.loss()
            result.backward(self.dy)
        self.assertEqual(tracker.close(), example(3, 202) | dict(backward_autocast=1))
        self.assertEqual(self.x.grad.count_nonzero(), 0)

    def test_fp32_amp_mirrors_and_restores_policy(self):
        t = self.torch
        tracker = self.install()
        with warnings.catch_warnings():
            # CPU checkpoint internals may warn when reconstructing FP32 AMP.
            warnings.filterwarnings("ignore", message="In CPU autocast.*")
            with t.autocast("cpu", dtype=t.bfloat16):
                t.set_autocast_dtype("cpu", t.float32)
                self.loss().backward(self.dy)
            with t.autocast("cpu", dtype=t.bfloat16):
                row = tracker.close()
                self.assertEqual(check._policy("cpu"), t.bfloat16)
        expected = example(3, 202) | dict(
            fp32_autocast=1, backward_autocast=1, backward_fp32=1
        )
        self.assertEqual(row, expected)

    def test_abort_and_conflicting_install(self):
        with self.assertRaises(ValueError):
            check.install(self.reuse, self.stock, rank=0, step=201)
        tracker = self.install()
        with self.assertRaises(ValueError):
            self.install()
        result = self.loss()
        with self.assertRaisesRegex(ValueError, "duplicate loss"):
            self.loss()
        tracker.remove()
        result.backward(self.dy)
        self.assertIsNone(tracker.dy)
        self.assertFalse(tracker.live.grads)

    def test_no_fallback(self):
        for chunk in (1, 4):
            tracker = self.install()
            with self.assertRaisesRegex(ValueError, "ineligible"):
                self.loss(chunk)
            tracker.remove()
        tracker = self.install()
        with self.torch.no_grad(), self.assertRaisesRegex(ValueError, "ineligible"):
            self.loss()
        tracker.remove()
        tracker = self.install()
        self.loss()
        with self.assertRaisesRegex(ValueError, "backward"):
            tracker.close()
        tracker = self.install()
        self.loss().backward(self.dy * 0)
        with self.assertRaisesRegex(ValueError, "upstream"):
            tracker.close()

    def test_wrong_loss_gradient_and_rng(self):
        original = self.reuse._reused_lddt_chunk

        def changed(x, **kw):
            y = original(x, **kw)
            if fault == "loss bits":
                return y + 1
            if fault == "slice gradient bits":
                return y + (x - x.detach()).sum(dim=(-2, -1))
            self.torch.rand(())
            return y

        for fault in ("loss bits", "slice gradient bits", "replay RNG"):
            tracker = self.install()
            self.loss().backward(self.dy)
            with (
                self.subTest(fault=fault),
                patch.object(self.reuse, "_reused_lddt_chunk", changed),
                self.assertRaisesRegex(ValueError, fault),
            ):
                tracker.close()
            self.assertIs(self.stock.run_low_mem_loss_fn, self.original)

    def test_changed_inputs_are_isolated(self):
        tracker = self.install()
        self.loss().backward(self.dy)
        source = self.kw["batch"]["ground_truth"]["atom_positions"]
        before = source.clone()

        def mutate(x, batch, **kw):
            batch["ground_truth"]["atom_positions"].zero_()
            return self.prepare(x=x, batch=batch, **kw)

        with (
            patch.object(self.reuse, "_prepare_lddt_reuse", mutate),
            self.assertRaisesRegex(ValueError, "modified replay input"),
        ):
            tracker.close()
        self.probe.same(before, source)

    def test_fallback_or_extra_preparation(self):
        original = self.reuse.run_low_mem_loss_fn

        def extra(loss_fn, x, kwargs, chunk_size):
            self.reuse._prepare_lddt_reuse(x[:, :2], **kwargs)
            return original(loss_fn, x, kwargs, chunk_size)

        for fallback in (True, False):
            tracker = self.install()
            self.loss().backward(self.dy)
            change = (
                patch.object(self.reuse, "_can_reuse_lddt", return_value=False)
                if fallback
                else patch.object(self.reuse, "run_low_mem_loss_fn", extra)
            )
            with (
                change,
                self.assertRaisesRegex(ValueError, "chunk dispatch|preparation count"),
            ):
                tracker.close()


if __name__ == "__main__":
    unittest.main()
