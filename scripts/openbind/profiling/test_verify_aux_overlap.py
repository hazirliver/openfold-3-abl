"""Receipt checks and a one-thread CPU simulation of the two CUDA streams."""

import random
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_aux_overlap as probe


def example(rank=0, step=201):
    return dict(
        version=1,
        crop=768,
        rank=rank,
        step=step,
        ready=1,
        embeddings=1,
        side_calls=1,
        serial_calls=1,
        joins=1,
        rng_checks=2,
        untouched=1,
        exact=1,
        fp32_autocast=1,
        fallbacks=0,
        alloc_retries=0,
        ooms=0,
        atoms=7000,
        input_tensors=900,
        input_bytes=100_000_000,
        field_mask=3,
        shape_checks=2,
        bitwise_checks=2,
        checked_bytes=112_000,
        total_bytes=80 << 30,
        peak_allocated_bytes=42 << 30,
        peak_reserved_bytes=50 << 30,
        embed_host_ns=31_000_000,
        embed_stream_ns=188_000_000,
        side_start_ns=36_000_000,
        side_stream_ns=310_000_000,
        overlap_ns=152_000_000,
        side_host_ns=312_000_000,
        serial_host_ns=260_000_000,
        serial_stream_ns=259_000_000,
    )


class Receipt(unittest.TestCase):
    def test_proofs(self):
        for rank in range(8):
            for step in range(201, 206):
                row = example(rank, step)
                self.assertIs(probe.validate(row, rank=rank, step=step), row)
        for field, value in (
            ("crop", 384),
            ("step", 200),
            ("rank", False),
            ("rank", 1),
            ("serial_calls", 2),
            ("side_calls", 0),
            ("fallbacks", 1),
            ("exact", 0),
            ("rng_checks", 1),
            ("untouched", 0),
            ("fp32_autocast", 2),
            ("overlap_ns", 151_999_999),
            ("serial_stream_ns", 0),
            ("field_mask", 5),
            ("bitwise_checks", 1),
            ("checked_bytes", 0),
            ("peak_reserved_bytes", 74 << 30),
            ("peak_allocated_bytes", 0),
            ("alloc_retries", 1),
            ("ooms", 1),
            ("unexpected", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.validate(example() | {field: value}, rank=0, step=201)
        # A real probe with no overlap must report zero, never fabricate a gain.
        probe.validate(example() | dict(side_start_ns=200_000_000, overlap_ns=0))
        with self.assertRaises(ValueError):
            probe.validate(example(), rank=False)


class _Stream:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def wait_event(self, e):
        self.owner.log.append((self.name, "wait", e.i))

    def wait_stream(self, stream):
        self.owner.log.append((self.name, "abort", stream.name))


class _Cuda:
    """Deterministic clocks in milliseconds. There is no synchronize method."""

    def __init__(self):
        self.log = []
        self.current = _Stream(self, "main")
        self.times = [0, 188, 36, 346, 355, 614]
        self.count = 0
        self.retries = 0

    def Event(self, *, enable_timing):
        i = self.count
        self.count += 1

        def record(stream):
            assert self.current is stream and enable_timing
            self.log.append((stream.name, "record", i))

        def elapsed_time(other):
            assert ("main", "record", 5) in self.log
            return self.times[other.i] - self.times[i]

        return SimpleNamespace(i=i, record=record, elapsed_time=elapsed_time)

    def Stream(self, *, device):
        return _Stream(self, "side")

    def current_stream(self, device):
        return self.current

    @contextmanager
    def stream(self, stream):
        old = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = old

    def get_device_properties(self, device):
        return SimpleNamespace(total_memory=80 << 30)

    def memory_stats(self, device):
        return {
            "allocated_bytes.all.peak": 42 << 30,
            "reserved_bytes.all.peak": 50 << 30,
            "num_alloc_retries": self.retries,
            "num_ooms": 0,
        }


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "CPU tensor runtime")
class Scheduling(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch

        self.torch = torch
        self.addCleanup(random.setstate, random.getstate())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.cuda = _Cuda()
        self.addCleanup(probe._side.cache_clear)
        test = self

        class Aux(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pairformer_embedding = torch.nn.Identity()

            def forward(self, *, batch, output, inplace_safe, offload_inference):
                y = self.pairformer_embedding(test.x)
                test.cuda.log.append("tail")
                test.assertIn(probe.PERM, batch)
                test.assertIs(batch[probe.GT]["atom_positions"], test.initial)
                return y.square().sum()

        self.model = SimpleNamespace(
            training=True, aux_heads=Aux(), synced_generator=np.random.default_rng(42)
        )
        self.x = torch.ones(4, requires_grad=True)
        self.pred = torch.zeros(1, 1, 8, 3)
        self.initial = torch.zeros_like(self.pred)
        self.batch = dict(
            token_mask=torch.ones(1, 1, 768),
            atom_mask=torch.ones(1, 1, 8),
            ground_truth=dict(
                atom_positions=self.initial,
                atom_resolved_mask=torch.ones(1, 1, 8),
                intra_filter_atomized=torch.ones(1, 1, 8),
                inter_filter_atomized=torch.eye(8)[None, None],
            ),
            ref_space_uid_to_perm=[{1: torch.arange(8)}],
            loss_weights={"test": torch.ones(())},
            extra=("private", False, None),
        )
        self.calls = []
        self.inject = lambda i, b: None

        def stock(*, batch, atom_positions_predicted):
            i = len(self.calls)
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(atom_positions_predicted, self.pred)
            self.assertEqual(self.cuda.current.name, "main" if i else "side")
            self.assertIs(batch["atom_mask"], self.batch["atom_mask"])
            if not i:
                for key in (probe.GT, probe.PERM, "loss_weights"):
                    self.assertIsNot(batch[key], self.batch[key])
                self.assertIsNot(batch[probe.PERM][0], self.batch[probe.PERM][0])
            else:
                self.assertIs(batch, self.batch)
            self.calls.append(batch)
            batch.pop(probe.PERM)
            for k, x in list(batch[probe.GT].items()):
                batch[probe.GT][k] = x.clone()
            self.inject(i, batch)

        self.owner = SimpleNamespace(safe_multi_chain_permutation_alignment=stock)
        self.stock = stock
        self.align = SimpleNamespace(
            safe_multi_chain_permutation_alignment=stock, naive_alignment=lambda: None
        )
        self.geometry = SimpleNamespace(logger=SimpleNamespace(warning=lambda: None))
        self.enterContext(
            patch.object(
                probe,
                "_runtime",
                return_value=(
                    torch.device("cpu"),
                    self.cuda,
                    self.owner,
                    self.align,
                    self.geometry,
                ),
            )
        )

    def install(self):
        t = probe.install(self.model, rank=4, step=205)
        self.addCleanup(t.remove)
        return t

    def heads(self):
        return self.model.aux_heads(
            batch=self.batch,
            output={"atom_positions_predicted": self.pred},
            inplace_safe=False,
            offload_inference=False,
        )

    def serial(self, **kwargs):
        with self.torch.no_grad():
            return self.owner.safe_multi_chain_permutation_alignment(
                batch=self.batch,
                atom_positions_predicted=kwargs.get("prediction", self.pred),
            )

    def clean(self):
        self.assertIs(self.owner.safe_multi_chain_permutation_alignment, self.stock)
        m = self.model.aux_heads
        self.assertFalse(m._forward_pre_hooks)
        self.assertFalse(m.pairformer_embedding._forward_hooks)
        self.assertFalse(m.pairformer_embedding._forward_pre_hooks)
        self.assertEqual(self.cuda.current.name, "main")

    def test_real_hooks_and_separate_input_containers(self):
        t = self.install()
        loss = self.heads()
        self.serial()
        loss.backward()
        row = t.close()
        self.assertEqual(row["shape_checks"], 4)
        self.assertEqual(row["checked_bytes"], 4 * (24 + 8 + 8 + 64))
        self.assertEqual(row["overlap_ns"], 152_000_000)
        self.assertEqual(
            self.cuda.log,
            [
                ("main", "record", 0),
                ("main", "record", 1),
                ("side", "wait", 0),
                ("side", "record", 2),
                ("side", "record", 3),
                "tail",
                ("main", "wait", 3),
                ("main", "record", 4),
                ("main", "record", 5),
            ],
        )
        self.assertIsNot(self.calls[0], self.batch)
        self.assertIs(self.batch, self.calls[1])
        self.assertIsNot(
            self.batch[probe.GT]["atom_positions"],
            self.calls[0][probe.GT]["atom_positions"],
        )
        self.assertEqual(self.x.grad.tolist(), [2.0] * 4)
        self.assertEqual(t.inputs, [])
        self.assertIsNone(t.private)
        self.clean()
        with self.assertRaises(ValueError):
            t.close()

    def test_explicit_fp32_scope(self):
        t = self.install()
        with (
            patch.object(self.torch, "is_autocast_enabled", return_value=True),
            patch.object(
                self.torch, "get_autocast_dtype", return_value=self.torch.float32
            ),
        ):
            self.heads()
            self.serial()
        self.assertEqual(t.close()["fp32_autocast"], 1)
        self.clean()

    def test_reject_bf16_before_copy(self):
        t = self.install()
        with (
            self.torch.autocast("cpu", dtype=self.torch.bfloat16),
            self.assertRaisesRegex(ValueError, "autocast target"),
        ):
            self.heads()
        self.assertFalse(self.calls)
        t.remove()
        self.clean()

    def test_reject_changed_context_at_join(self):
        t = self.install()
        self.heads()
        with (
            patch.object(self.torch, "is_autocast_enabled", return_value=True),
            patch.object(
                self.torch, "get_autocast_dtype", return_value=self.torch.float32
            ),
            self.assertRaisesRegex(ValueError, "changed autocast policy"),
        ):
            self.serial()
        t.remove()
        self.clean()

    def test_signed_zero_is_not_exact(self):
        self.inject = lambda i, b: (
            b[probe.GT]["atom_positions"].neg_() if not i else None
        )
        t = self.install()
        self.heads()
        with self.assertRaisesRegex(ValueError, "output bytes"):
            self.serial()
        t.remove()
        self.clean()

    def test_private_write_outside_targets(self):
        self.inject = lambda i, b: b["loss_weights"].clear() if not i else None
        t = self.install()
        self.heads()
        self.assertIn("test", self.batch["loss_weights"])
        with self.assertRaisesRegex(ValueError, "unexpected field"):
            self.serial()
        t.remove()
        self.clean()

    def test_dtype_mismatch(self):
        def inject(i, batch):
            if i == 0:
                target = batch[probe.GT]
                target["atom_positions"] = target["atom_positions"].double()

        self.inject = inject
        t = self.install()
        self.heads()
        with self.assertRaisesRegex(ValueError, "output metadata"):
            self.serial()
        t.remove()
        self.clean()

    def test_real_container_update_with_all_optional_fields(self):
        try:
            from openfold3.core.utils import permutation_alignment as align
        except ImportError as exc:
            self.skipTest(f"optional runtime: {type(exc).__name__}")

        self.batch.pop("extra")
        self.batch["loss_weights"]["test"] = self.torch.ones(1, 1)
        gt = self.batch[probe.GT]
        gt["intra_ab_ag_type_atomized"] = self.torch.arange(8)[None, None]
        gt["inter_ab_ag_type_atomized"] = self.torch.eye(8)[None, None].transpose(
            -1, -2
        )
        expected = {k: v.clone() for k, v in gt.items()}
        self.stock = align.safe_multi_chain_permutation_alignment
        self.align.safe_multi_chain_permutation_alignment = self.stock
        self.owner.safe_multi_chain_permutation_alignment = self.stock

        def passthrough(*, batch, atom_positions_predicted):
            return {k: x.clone() for k, x in batch[probe.GT].items()}

        with patch.object(align, "multi_chain_permutation_alignment", passthrough):
            t = self.install()
            self.heads()
            self.serial()
            row = t.close()
        self.assertEqual((row["field_mask"], row["bitwise_checks"]), (63, 6))
        self.assertNotIn(probe.PERM, self.batch)
        for key, tensor in expected.items():
            self.assertTrue(self.torch.equal(gt[key], tensor))
        self.clean()

    def test_fallback_or_rng_or_mutation(self):
        for kind in ("fallback", "warning", "rng", "version", "exception"):
            with self.subTest(kind=kind):
                self.calls.clear()
                self.cuda.count = 0

                def bad(i, b, kind=kind):
                    if kind == "fallback":
                        self.align.naive_alignment()
                    elif kind == "warning":
                        self.geometry.logger.warning()
                    elif kind == "rng":
                        random.random()
                    elif kind == "version":
                        b["token_mask"].add_(0)
                    else:
                        raise RuntimeError("simulated abort")

                self.inject = bad
                t = self.install()
                with self.assertRaises(
                    RuntimeError if kind == "exception" else ValueError
                ):
                    self.heads()
                t.remove()
                self.assertEqual(self.cuda.log[-1], ("main", "abort", "side"))
                self.clean()

    def test_wrong_serial_input(self):
        t = self.install()
        self.heads()
        with self.assertRaisesRegex(ValueError, "serial input"):
            self.serial(prediction=self.pred.clone())
        t.remove()
        self.clean()

    def test_incomplete(self):
        t = self.install()
        self.heads()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            t.close()
        self.assertEqual(self.cuda.log[-1], ("main", "abort", "side"))
        self.clean()

    def test_failed_install(self):
        with (
            patch.object(
                self.model.aux_heads.pairformer_embedding,
                "register_forward_hook",
                side_effect=RuntimeError("registration"),
            ),
            self.assertRaises(RuntimeError),
        ):
            self.install()
        self.clean()

    def test_allocator(self):
        t = self.install()
        self.heads()
        self.serial()
        self.cuda.retries += 1
        with self.assertRaisesRegex(ValueError, "allocator"):
            t.close()
        self.clean()


if __name__ == "__main__":
    unittest.main()
