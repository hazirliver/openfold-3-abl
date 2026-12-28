"""Run the installed attention autograd function on small CPU checkpoints."""

import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_slot_observer as fixture
from scripts.openbind.profiling import tpf_slot_inputs as inputs

DELTA = "turbopairformer_triangle_delta_shadow_out"
SR = "turbopairformer_triangle_sr_backward"
slots = inputs.slots


@unittest.skipUnless(
    find_spec("torch") and find_spec("turbopairformer"), "CPU torch and TPF required"
)
class WheelReplay(unittest.TestCase):
    step = fixture.ReplayTest.step

    def setUp(self):
        import torch
        from turbopairformer import _triangle_attention as adapter
        from turbopairformer import triangle_dq_dbias as sr

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.x = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        self.failure = None
        self.fresh, self.deltas, self.gradients = [], [], []

        def launch(q, k, v, mask, bias, out, lse, shadow):
            out.copy_(q.transpose(2, 3))
            lse.fill_(2)
            shadow.zero_()
            if torch._C._current_graph_task_id() >= 0:
                self.fresh.append((out.data_ptr(), lse.data_ptr(), shadow.data_ptr()))
                if self.failure == "shadow":
                    shadow.neg_()

        def delta(dy, out, shadow, dst):
            self.deltas.append(
                (dy.data_ptr(), out.data_ptr(), shadow.data_ptr(), dst.data_ptr())
            )
            dst.copy_((dy.float() * (out + shadow)).sum(-1).transpose(2, 3))
            if len(self.deltas) == 2 and self.failure == "delta":
                dst.add_(1)

        # SR's public wrapper requires 64-wide blocks. Replace it at n=4
        # while retaining the wheel's real autograd and saved-tensor path.
        def backward(q, k, v, dy, lse, d, mask, bias):
            self.gradients.append((dy.data_ptr(), lse.data_ptr(), d.data_ptr()))
            result = (
                dy.transpose(2, 3).contiguous(),
                torch.zeros_like(k),
                torch.zeros_like(v),
                torch.zeros_like(bias, dtype=torch.float32),
            )
            if len(self.gradients) == 2:
                if self.failure == "rng":
                    torch.rand(1)
                elif type(self.failure) is int:
                    result[self.failure].neg_()  # Include signed-zero mismatches.
            return result

        self.ext = SimpleNamespace(**{slots.ENTRY: launch})
        self.delta = SimpleNamespace(**{DELTA: delta})
        self.sr = sr
        self.launch, self.reduce, self.backward = launch, delta, backward
        self.enterContext(patch.object(sr, SR, backward))
        self.enterContext(patch.object(torch.cuda, "device", nullcontext))
        self.enterContext(patch.object(inputs, "_groups", return_value=()))
        self.enterContext(
            patch.object(inputs, "_headroom", return_value=48 * slots.GIB)
        )
        for attr, value in (
            ("distributed_execution_flag", True),
            ("_forward_extension", self.ext),
            ("_delta_extension", self.delta),
        ):
            self.enterContext(patch.object(adapter, attr, return_value=value))

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mha = torch.nn.Identity()

            def forward(self, x, transpose_bias=False):
                q = x.reshape(1, 4, 4, 4, 32).transpose(2, 3).contiguous()
                mask = torch.zeros(1, 4, 1, 1, 4)
                bias = x.new_zeros(1, 1, 4, 4, 4)
                result = adapter._TurboPairFormerTriangleAttention.apply(
                    q, q + 1, q - 1, mask, bias.detach(), bias, (1,), (1,)
                )
                # Produce a changing live cotangent at successive checkpoints.
                return result.view(x.shape) * 0.9375

        self.layers = [Layer() for _ in range(slots.LIMIT)]
        self.untracked = Layer()

    def attach(self, memory=fixture.memory):
        from scripts.openbind.profiling import tpf_slot_vjp as probe

        tracker = probe._Tracker(4, self.x.device, self.ext, memory)
        self.addCleanup(tracker.remove)
        tracker.watch(self.delta, self.sr)
        for i, layer in enumerate(self.layers):
            tracker.bind(layer, i)
        return tracker

    def restored(self, tracker):
        self.assertTrue(tracker.closed)
        self.assertFalse(tracker.saved or tracker.inputs)
        self.assertFalse(tracker.fresh or tracker.reductions)
        self.assertIs(getattr(self.ext, slots.ENTRY), self.launch)
        self.assertIs(getattr(self.delta, DELTA), self.reduce)
        self.assertIs(getattr(self.sr, SR), self.backward)
        for layer in self.layers:
            self.assertNotIn("forward", vars(layer))

    def test_checkpoint_replay(self):
        import torch

        n = slots.LIMIT
        for early_stop in (False, True):
            with torch.random.fork_rng(devices=[]):
                expected = self.step(1, early_stop=early_stop)
            self.fresh.clear()
            self.deltas.clear()
            self.gradients.clear()
            tracker = self.attach()
            actual = self.step(1, early_stop=early_stop)
            proof = tracker.close()
            self.restored(tracker)
            for x, y in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(x, y))
            for key in ("restored", "delta_pairs", "vjp_pairs"):
                self.assertEqual(proof[key], n)
            self.assertEqual(proof["vjp_tensors"], n * 4)
            self.assertEqual(proof["restore_tensors"], n * 3)
            self.assertEqual(proof["vjp_rng_checks"], n * 2)
            self.assertEqual(proof["vjp_memory_samples"], n * 2)
            self.assertEqual(proof["min_vjp_free_bytes"], fixture.memory(None)[0])
            self.assertEqual(proof["early_stops"], n // 2 if early_stop else 0)
            self.assertEqual(len(self.fresh), n)
            self.assertEqual(len(self.deltas), 2 * n)
            self.assertEqual(len(self.gradients), 2 * n)
            for i in range(0, 2 * n, 2):
                live, fresh = self.deltas[i : i + 2]
                grad, control = self.gradients[i : i + 2]
                self.assertEqual(live[0], fresh[0])
                self.assertEqual(grad[::2], (live[0], live[3]))
                self.assertEqual(control[::2], (fresh[0], fresh[3]))
                self.assertNotEqual(grad[1], control[1])
                for j in range(1, 4):
                    self.assertNotEqual(live[j], fresh[j])
                self.assertIn((fresh[1], control[1], fresh[2]), self.fresh)

    def test_untracked_passes_once(self):
        import torch

        tracker = self.attach()
        torch.autograd.grad(self.untracked(self.x).sum(), self.x)
        self.assertEqual(len(self.deltas), 1)
        self.assertEqual(len(self.gradients), 1)
        self.step(0)
        self.assertEqual(tracker.close()["vjp_pairs"], slots.LIMIT)
        self.assertEqual(len(self.deltas), 1 + 2 * slots.LIMIT)
        self.assertEqual(len(self.gradients), 1 + 2 * slots.LIMIT)
        self.restored(tracker)

    def test_bad_control_or_rng_aborts(self):
        labels = {"shadow": "restore bytes", "delta": "delta bytes", "rng": "RNG"}
        for failure in (*labels, 0, 1, 2, 3):
            with self.subTest(failure=failure):
                self.failure = failure
                self.deltas.clear()
                self.gradients.clear()
                tracker = self.attach()
                label = labels.get(failure, "gradient bytes")
                with self.assertRaisesRegex(ValueError, label):
                    self.step(0)
                tracker.remove()
                self.restored(tracker)

    def test_backward_memory_guard(self):
        def memory(device):
            sample = fixture.memory(device)
            if self.deltas:
                return (slots.HEADROOM - 1, *sample[1:])
            return sample

        tracker = self.attach(memory)
        with self.assertRaisesRegex(ValueError, "backward memory"):
            self.step(0)
        self.assertEqual(len(self.deltas), 2)
        self.assertFalse(self.gradients)
        tracker.remove()
        self.restored(tracker)


if __name__ == "__main__":
    unittest.main()
