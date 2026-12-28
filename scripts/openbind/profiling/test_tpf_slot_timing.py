"""Exercise single-use replay with the wheel's autograd and CPU kernel doubles."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import get_ident
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_slot_observer as passive
from scripts.openbind.profiling import test_tpf_slot_vjp as fixture
from scripts.openbind.profiling import tpf_slot_observer as slots


@unittest.skipUnless(
    find_spec("torch") and find_spec("turbopairformer"), "CPU torch and TPF required"
)
class TimingReplay(unittest.TestCase):
    step = fixture.WheelReplay.step

    def setUp(self):
        import torch

        fixture.WheelReplay.setUp(self)
        self.calls, self.buffers = [], []

        def kernel(q, k, v, mask, bias, out, lse, shadow):
            self.calls.append(torch._C._current_graph_task_id() >= 0)
            self.launch(q, k, v, mask, bias, out, lse, shadow)
            # Make each auxiliary distinguishable across sites and updates.
            lse.copy_(q[..., 0])
            shadow.copy_(v.transpose(2, 3))

        def delta(dy, out, shadow, dst):
            self.buffers.extend((out.detach().clone(), shadow.detach().clone()))
            self.reduce(dy, out, shadow, dst)

        def backward(q, k, v, dy, lse, d, mask, bias):
            self.buffers.extend((lse.detach().clone(), d.detach().clone()))
            return self.backward(q, k, v, dy, lse, d, mask, bias)

        self.ext_kernel = kernel
        self.enterContext(patch.object(self.ext, slots.ENTRY, kernel))
        self.enterContext(patch.object(self.delta, fixture.DELTA, delta))
        self.enterContext(patch.object(self.sr, fixture.SR, backward))

    def attach(self, memory=passive.memory):
        from scripts.openbind.profiling import tpf_slot_timing as timing

        tracker = timing._Tracker(4, self.x.device, self.ext, memory)
        self.addCleanup(tracker.remove)
        for i, layer in enumerate(self.layers):
            tracker.bind(layer, i)
        return tracker

    def check_removed(self, tracker):
        tracker.remove()
        self.assertFalse(tracker.saved)
        self.assertIs(getattr(self.ext, slots.ENTRY), self.ext_kernel)
        for layer in self.layers:
            self.assertNotIn("forward", vars(layer))

    def trial(self, cycles, early_stop):
        self.calls.clear()
        self.buffers.clear()
        result = self.step(cycles, early_stop=early_stop)
        self.assertEqual(len(self.buffers), 4 * slots.LIMIT)
        return (*result, *self.buffers)

    def test_repeated_updates(self):
        import torch

        variants = ((1, True), (3, False), (0, True))
        samples = [torch.randn_like(self.x, requires_grad=True) for _ in variants]
        n = slots.LIMIT
        with torch.random.fork_rng(devices=[]):
            expected = []
            for self.x, (cycles, stop) in zip(samples, variants, strict=True):
                expected.append(self.trial(cycles, stop))
                self.assertEqual(len(self.calls), (cycles + 2) * n)
                self.assertEqual(sum(self.calls), n)
        tracker = self.attach()
        for i, (cycles, stop) in enumerate(variants):
            self.x = samples[i]
            tracker.start_step(201 + i)
            actual = self.trial(cycles, stop)
            receipt = tracker.finish_step(201 + i)
            self.assertEqual(receipt["forward"], n)
            self.assertEqual(receipt["restored"], n)
            self.assertEqual(receipt["no_grad"], cycles * n)
            self.assertEqual(receipt["native"], (cycles + 1) * n)
            self.assertEqual(receipt["early_stops"], n // 2 if stop else 0)
            self.assertEqual(receipt["copy_count"], 3 * n)
            self.assertEqual(receipt["released"], n)
            self.assertFalse(tracker.saved)
            self.assertEqual(self.calls, [False] * ((cycles + 1) * n))
            for a, b in zip(actual, expected[i], strict=True):
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        self.check_removed(tracker)
        self.trial(0, True)
        self.assertEqual(sum(self.calls), n)

    def test_untracked_checkpoint_passes_through(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        tracker = self.attach()
        tracker.start_step(201)
        y = checkpoint(self.untracked, self.x, use_reentrant=False)
        torch.autograd.grad(y.sum(), self.x)
        self.assertEqual(self.calls, [False, True])
        self.trial(0, True)
        receipt = tracker.finish_step(201)
        self.assertEqual(receipt["restored"], slots.LIMIT)
        self.assertEqual(receipt["forward"], slots.LIMIT)
        self.check_removed(tracker)

    def loss(self):
        from torch.utils.checkpoint import checkpoint

        def pair(z, i):
            a = self.layers[i](z)
            b = self.layers[i + 1](a.transpose(1, 2), transpose_bias=True)
            return b.transpose(1, 2).contiguous()

        z = self.x
        for site in range(0, slots.LIMIT, 2):
            z = checkpoint(pair, z, site, use_reentrant=False)
        return z.sum()

    def test_second_backward_cannot_reuse_slots(self):
        import torch

        tracker = self.attach()
        tracker.start_step(201)
        loss = self.loss()
        torch.autograd.grad(loss, self.x, retain_graph=True)
        self.assertEqual(self.calls, [False] * slots.LIMIT)
        with self.assertRaises(ValueError):
            torch.autograd.grad(loss, self.x)
        self.check_removed(tracker)

    def test_replay_on_another_autograd_thread(self):
        import torch

        expected = torch.autograd.grad(self.loss(), self.x)[0]
        self.calls.clear()
        tracker = self.attach()
        tracker.start_step(201)
        loss = self.loss()

        # The trainer thread starts the step and finishes after backward.
        # A CUDA autograd worker may issue all recomputations in between.
        def backward():
            return get_ident(), torch.autograd.grad(loss, self.x)[0]

        with ThreadPoolExecutor(max_workers=1) as pool:
            owner, gradient = pool.submit(backward).result(timeout=10)
        self.assertNotEqual(owner, get_ident())
        self.assertTrue(torch.equal(gradient, expected))
        self.assertEqual(tracker.finish_step(201)["restored"], slots.LIMIT)
        self.assertEqual(self.calls, [False] * slots.LIMIT)
        self.check_removed(tracker)

    def test_changed_slot_rejected(self):
        import torch

        tracker = self.attach()
        tracker.start_step(201)
        loss = self.loss()
        stored = tracker.saved[slots.LIMIT - 2][0]
        stored[1].add_(1)
        with self.assertRaises(ValueError):
            torch.autograd.grad(loss, self.x)
        self.check_removed(tracker)

    def test_memory_pressure_at_cache_peak(self):
        observations = 0

        def memory(device):
            nonlocal observations
            observations += 1
            sample = passive.memory(device)
            if observations == 2:
                return (slots.HEADROOM - 1, *sample[1:])
            return sample

        tracker = self.attach(memory)
        tracker.start_step(201)
        with self.assertRaises(ValueError):
            self.loss()
        self.assertEqual(observations, 2)
        self.check_removed(tracker)

    def test_partial_step_rejected(self):
        tracker = self.attach()
        tracker.start_step(201)
        self.layers[0](self.x)
        with self.assertRaises(ValueError):
            tracker.finish_step(201)
        self.check_removed(tracker)


if __name__ == "__main__":
    unittest.main()
