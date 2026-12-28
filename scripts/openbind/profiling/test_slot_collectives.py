"""Offline test of the scoped collective observer using metadata-only doubles."""

import hashlib
import json
import sys
import unittest
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import slot_collectives as probe

GIB = 2**30


def example():
    row = dict(
        version=1,
        parameters=4147,
        flat_elements=368293788,
        flat_bytes=1473175152,
        reductions=3,
        memory_samples=6,
        alloc_retries=0,
        ooms=0,
        total_bytes=79 * GIB,
        min_free_bytes=16 * GIB,
        peak_allocated_bytes=56 * GIB,
        peak_reserved_bytes=60 * GIB,
    )
    for i in (1, 2, 3):
        for phase in ("pre", "post"):
            key = f"sum{i}_{phase}_"
            row[key + "free_bytes"] = (16 if i == 3 and phase == "post" else 17) * GIB
            row[key + "allocated_bytes"] = (14 if i == 3 else 12) * GIB
            row[key + "reserved_bytes"] = 60 * GIB
            row[key + "peak_allocated_bytes"] = 56 * GIB
            row[key + "peak_reserved_bytes"] = 60 * GIB
    return row


class ProofTest(unittest.TestCase):
    def test_source_and_fields(self):
        raw = rerun.git("show", f"{rerun.BASE}:openfold3/core/utils/grad_manager.py")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), probe.MANAGER)
        row = json.loads(json.dumps(example()))
        self.assertIs(probe.validate(row), row)
        for k, v in row.items():
            for invalid in (False, float(v), -1):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    probe.validate(row | {k: invalid})
            with self.assertRaises(ValueError):
                probe.validate({key: v for key, v in row.items() if key != k})

    def test_invalid_measurements(self):
        for bad in (
            dict(memory_samples=5),
            dict(alloc_retries=1),
            dict(ooms=1),
            dict(reductions=4),
            dict(total_bytes=82 * GIB),
            dict(parameters=4148),
            dict(flat_elements=368293787),
            dict(flat_bytes=1473175151),
            dict(min_free_bytes=17 * GIB),
            dict(peak_reserved_bytes=61 * GIB),
            dict(peak_allocated_bytes=55 * GIB),
            dict(sum1_pre_free_bytes=20 * GIB),
            dict(sum1_pre_allocated_bytes=57 * GIB),
            dict(sum1_post_peak_allocated_bytes=54 * GIB),
            dict(sum2_pre_peak_reserved_bytes=61 * GIB),
            dict(sum3_post_free_bytes=8 * GIB - 1, min_free_bytes=8 * GIB - 1),
            dict(sum3_post_peak_reserved_bytes=72 * GIB, peak_reserved_bytes=72 * GIB),
            dict(extra=9),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                probe.validate(example() | bad)


class Device:
    type = "cuda"
    index = 2


DEVICE = Device()
SUM = object()


class Tensor:
    device = DEVICE
    requires_grad = False
    layout = "strided"

    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    def is_contiguous(self):
        return True


class Parameter(Tensor):
    requires_grad = True

    def numel(self):
        return self.shape[0]


class Strategy:
    def __init__(self):
        self.events = []
        self.failure = None

    def reduce(self, value, *, reduce_op):
        self.events.append("reduce")
        if self.failure:
            raise self.failure
        return value


class Manager:
    def __init__(self, strategy):
        self._trainer = SimpleNamespace(
            strategy=strategy, global_rank=2, local_rank=2, world_size=8
        )
        # The first update can start before the accumulator has moved.
        self.device = None
        self._params_to_update = {k: Parameter((1,), "float32") for k in range(4147)}
        self._params_to_update[0].shape = (368293788 - 4146,)
        self.payloads = [
            Tensor((), "int64"),
            Tensor((4147,), "int64"),
            Tensor((368293788,), "float32"),
        ]
        self.op = SUM

    def _sync_and_average_grads(self):
        for value in self.payloads:
            result = self._trainer.strategy.reduce(value, reduce_op=self.op)
            if result is not value:
                raise AssertionError("Changed return value")
        return self


def marker(method):
    @wraps(method)
    def marked(*args, **kwargs):
        return method(*args, **kwargs)

    return marked


class HookTest(unittest.TestCase):
    def setUp(self):
        self.strategy = Strategy()
        self.manager = Manager(self.strategy)
        torch = SimpleNamespace(
            __version__="2.10.0+cu128",
            Tensor=Tensor,
            device=Device,
            nn=SimpleNamespace(Parameter=Parameter),
            cuda=SimpleNamespace(
                current_device=lambda: 2,
                get_device_name=lambda d: "NVIDIA H100 80GB HBM3",
                get_device_capability=lambda d: (9, 0),
            ),
            is_grad_enabled=lambda: False,
            int64="int64",
            float32="float32",
            strided="strided",
            distributed=SimpleNamespace(ReduceOp=SimpleNamespace(SUM=SUM)),
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "pytorch_lightning.strategies": SimpleNamespace(
                        DDPStrategy=Strategy
                    ),
                    "openfold3.core.utils": SimpleNamespace(
                        grad_manager=SimpleNamespace(PerSampleGradManager=Manager)
                    ),
                },
            )
        )
        self.pin = self.enterContext(patch.object(probe.slots, "_pin"))
        self.samples = [
            (17 * GIB, 79 * GIB, 12 * GIB, 60 * GIB, 56 * GIB, 60 * GIB, 0, 0)
        ] * 4 + [
            (x * GIB, 79 * GIB, 14 * GIB, 60 * GIB, 56 * GIB, 60 * GIB, 0, 0)
            for x in (17, 16)
        ]

        def read(device):
            self.assertIs(device, DEVICE)
            self.strategy.events.append("sample")
            return self.samples.pop(0)

        self.enterContext(patch.object(probe.slots, "_memory", read))

    def attach(self):
        tracker = probe.install(self.manager, self.strategy, DEVICE)
        self.addCleanup(tracker.remove)
        self.manager.device = DEVICE
        return tracker

    def test_real_boundaries_and_restore_markers(self):
        sync = self.manager._sync_and_average_grads = marker(
            self.manager._sync_and_average_grads
        )
        reduce = self.strategy.reduce = marker(self.strategy.reduce)
        tracker = self.attach()
        self.assertIs(self.strategy.reduce, reduce)
        self.strategy.reduce(None, reduce_op=SUM)
        self.assertIs(self.manager._sync_and_average_grads(), self.manager)
        self.assertIs(self.strategy.reduce, reduce)
        self.strategy.reduce(None, reduce_op=SUM)
        self.assertEqual(
            self.strategy.events,
            ["reduce"] + ["sample", "reduce", "sample"] * 3 + ["reduce"],
        )
        self.assertEqual(tracker.close(), example())
        self.assertIs(self.manager._sync_and_average_grads, sync)
        self.assertIs(self.strategy.reduce, reduce)
        tracker.remove()
        with self.assertRaises(ValueError):
            tracker.close()

    def test_no_call_duplicate_and_abort(self):
        tracker = self.attach()
        with self.assertRaises(ValueError):
            self.attach()
        with self.assertRaises(ValueError):
            tracker.close()
        self.assertNotIn(probe.SYNC, vars(self.manager))
        tracker = self.attach()
        self.manager._sync_and_average_grads()
        with self.assertRaises(ValueError):
            self.manager._sync_and_average_grads()
        with self.assertRaises(ValueError):
            tracker.close()
        tracker = self.attach()
        tracker.remove()
        tracker.remove()
        self.assertNotIn(probe.SYNC, vars(self.manager))
        self.assertNotIn("reduce", vars(self.strategy))

    def test_broken_collective(self):
        self.strategy.failure = RuntimeError("abort")
        tracker = self.attach()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            self.manager._sync_and_average_grads()
        self.assertNotIn(probe.SYNC, vars(self.manager))
        self.assertNotIn("reduce", vars(self.strategy))
        with self.assertRaises(ValueError):
            tracker.close()

    def test_wrong_return_dtype_still_restores_marker(self):
        original = self.strategy.reduce

        @wraps(original)
        def bad_result(value, *, reduce_op):
            original(value, reduce_op=reduce_op)
            return Tensor(value.shape, "float32")

        self.strategy.reduce = bad_result
        tracker = self.attach()
        with self.assertRaises(ValueError):
            self.manager._sync_and_average_grads()
        self.assertEqual(self.strategy.events, ["sample", "reduce", "sample"])
        self.assertIs(self.strategy.reduce, bad_result)
        self.assertNotIn(probe.SYNC, vars(self.manager))
        with self.assertRaises(ValueError):
            tracker.close()

    def test_reject_metadata_and_bad_counters(self):
        for target, field, value in (
            (self.manager, "op", object()),
            (self.manager, "payloads", self.manager.payloads[:2]),
            (self.manager, "payloads", self.manager.payloads * 2),
            (self.manager._params_to_update[0], "shape", (1,)),
            (self.manager.payloads[0], "shape", (1,)),
            (self.manager.payloads[1], "dtype", "float32"),
            (self.manager.payloads[2], "device", Device()),
            (self.manager.payloads[2], "shape", (368293788, 1)),
            (self.manager.payloads[2], "is_contiguous", lambda: False),
        ):
            with (
                self.subTest(field=field),
                patch.object(target, field, value),
                patch.object(self, "samples", self.samples.copy()),
            ):
                tracker = self.attach()
                with self.assertRaises(ValueError):
                    self.manager._sync_and_average_grads()
                with self.assertRaises(ValueError):
                    tracker.close()
                self.assertNotIn("reduce", vars(self.strategy))
        for index, value in ((0, 7 * GIB), (1, 80 * GIB), (6, 1), (7, 1), (6, False)):
            with (
                self.subTest(index=index),
                patch.object(self, "samples", self.samples.copy()),
            ):
                self.samples[1] = tuple(
                    value if j == index else v for j, v in enumerate(self.samples[1])
                )
                self.attach()
                with self.assertRaises(ValueError):
                    self.manager._sync_and_average_grads()

    def test_provenance(self):
        with self.assertRaises(ValueError):
            probe.install(self.manager, Strategy(), DEVICE)
        with (
            patch.object(self.manager._trainer, "global_rank", 3),
            self.assertRaises(ValueError),
        ):
            self.attach()
        with (
            patch.object(self.strategy, "reduce", Strategy().reduce),
            self.assertRaises(ValueError),
        ):
            self.attach()
        self.pin.side_effect = ValueError
        with self.assertRaises(ValueError):
            self.attach()
