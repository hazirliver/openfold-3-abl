"""Exercise the reduction probe with CPU-only tensor metadata and fake counters."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling.verify_reduce_memory import (
    install,
    release_once,
    validate,
)


class ProbeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def simulate(self, rank, fail=False, per_node=4, release=False):
        device = rank % per_node
        out = self.root / f"rank-{rank}"
        out.mkdir()
        log = out / "reduce-memory.jsonl"
        elements = 368_293_788
        gib = 1 << 30
        failed = False
        emptied = False

        def empty_cache():
            nonlocal emptied
            self.assertFalse(emptied)
            self.assertEqual(calls, [1, 4147, "flatten"])
            emptied = True

        def free(index):
            self.assertFalse(failed, "CUDA queried after failure")
            self.assertEqual(index, device)
            return ((30 if emptied else 6) * gib - rank, 80 * gib)

        cuda = SimpleNamespace(
            current_device=lambda: device,
            mem_get_info=free,
            memory_allocated=lambda _: 20 * gib,
            max_memory_allocated=lambda _: 60 * gib,
            memory_reserved=lambda _: (46 if emptied else 70) * gib,
            empty_cache=empty_cache,
            max_memory_reserved=lambda _: 72 * gib,
        )
        op = object()
        torch = SimpleNamespace(
            cuda=cuda,
            distributed=SimpleNamespace(ReduceOp=SimpleNamespace(SUM=op)),
        )

        def tensor(n, dtype="torch.float32"):
            return SimpleNamespace(
                dtype=dtype,
                numel=lambda: n,
                element_size=lambda: 4 if dtype == "torch.float32" else 8,
                get_device=lambda: device,
            )

        flat = tensor(elements)
        grads = [tensor(1)] * 4146 + [tensor(elements - 4146)]
        calls = []

        def flatten(values):
            self.assertIs(values, grads)
            calls.append("flatten")
            return flat

        def reduce(value, *, reduce_op):
            nonlocal failed
            self.assertIs(reduce_op, op)
            calls.append(value.numel())
            if fail and value is flat:
                # The pre-call record must already be readable even if the
                # process dies without running a Python exception handler.
                last = json.loads(log.read_text().splitlines()[-1])
                self.assertEqual((last["op"], last["phase"]), ("sum3", "pre"))
                failed = True
                raise RuntimeError("mocked CUDA failure")
            return value

        module = SimpleNamespace(_flatten_dense_tensors=flatten)
        trainer = SimpleNamespace(
            strategy=SimpleNamespace(reduce=reduce),
            world_size=8,
            global_rank=rank,
            local_rank=device,
            global_step=200,
        )

        def sync():
            trainer.strategy.reduce(tensor(1, "torch.int64"), reduce_op=op)
            trainer.strategy.reduce(tensor(4147, "torch.int64"), reduce_op=op)
            value = module._flatten_dense_tensors(grads)
            return trainer.strategy.reduce(value, reduce_op=op)

        manager = SimpleNamespace(_sync_and_average_grads=sync)
        modules = {
            "torch": torch,
            "openfold3.core.utils": SimpleNamespace(grad_manager=module),
        }
        with patch.dict(sys.modules, modules):
            install(
                SimpleNamespace(grad_manager=manager), trainer, out, per_node, release
            )
        for step in range(201, 202 if fail else 206):
            trainer.global_step = step - 1
            calls.clear()
            if fail:
                with self.assertRaisesRegex(RuntimeError, "mocked CUDA failure"):
                    manager._sync_and_average_grads()
            else:
                self.assertIs(manager._sync_and_average_grads(), flat)
            self.assertEqual(calls, [1, 4147, "flatten", elements])
            self.assertIs(trainer.strategy.reduce, reduce)
            self.assertIs(module._flatten_dense_tensors, flatten)
        return log

    def test_full_prefix_and_tampering(self):
        files = [self.simulate(rank) for rank in range(8)]
        result = validate(self.root)
        self.assertEqual(result["flat_bytes"], 1_473_175_152)
        self.assertEqual(result["sums"], 120)
        self.assertEqual(result["events"], 320)
        self.assertEqual(result["pre_sum3_min_free"]["rank"], 7)
        self.assertEqual(result["max_outside_estimate_bytes"], (4 << 30) + 7)

        lines = files[3].read_text().splitlines()
        for field, bad in (
            ("rank", 4),
            ("device", 0),
            ("step", 202),
            ("op", "sum1"),
            ("phase", "post"),
            ("elements", 1),
            ("dtype", "torch.bfloat16"),
            ("payload_bytes", 0),
            ("peak_allocated_bytes", 22 << 30),
            ("peak_reserved_bytes", 65 << 30),
            ("allocated_bytes", True),
            ("free_bytes", -1),
            ("total_bytes", 79 << 30),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = lines.copy()
                rows[6] = json.dumps({**json.loads(rows[6]), field: bad})
                files[3].write_text("\n".join(rows))
                validate(self.root)
        files[3].write_text("\n".join(lines[:-1]))
        with self.assertRaises(ValueError):
            validate(self.root)
        files[3].unlink()
        with self.assertRaises(ValueError):
            validate(self.root)

    def test_single_node(self):
        for rank in range(8):
            self.simulate(rank, per_node=8)
        summary = validate(self.root, 8)
        self.assertEqual(summary["per_node"], 8)
        self.assertEqual([r["device"] for r in summary["first_sum3"]], list(range(8)))
        with self.assertRaises(ValueError):
            validate(self.root, 4)

    def test_release_before_first_large_sum_only(self):
        for rank in range(8):
            self.simulate(rank, release=True)
        with self.assertRaises(ValueError):
            validate(self.root)
        summary = validate(self.root, release=True)
        self.assertEqual(len(summary["cache_release"]), 8)
        self.assertTrue(all(row["triggered"] for row in summary["cache_release"]))
        self.assertEqual(summary["first_sum3"][0]["free_bytes"], 30 << 30)
        path = self.root / "rank-0/cache-release.json"
        path.write_text(
            json.dumps({**json.loads(path.read_text()), "triggered": False})
        )
        with self.assertRaises(ValueError):
            validate(self.root, release=True)

    def test_release_threshold_and_abort(self):
        calls = []
        for free in (8, 3):
            cuda = SimpleNamespace(
                mem_get_info=lambda _, x=free: (x << 30, 80 << 30),
                empty_cache=lambda: calls.append(1),
                memory_allocated=lambda _: 12 << 30,
                memory_reserved=lambda _: 60 << 30,
            )
            path = self.root / str(free)
            if free == 8:
                release_once(cuda, 0, path)
                self.assertFalse(calls)
            else:
                with self.assertRaises(RuntimeError):
                    release_once(cuda, 0, path)
                self.assertEqual(calls, [1])

    def test_first_update_failure_is_preserved_and_rejected(self):
        files = [self.simulate(rank, fail=rank == 3) for rank in range(8)]
        events = [json.loads(line) for line in files[3].read_text().splitlines()]
        self.assertEqual(len(events), 8)
        self.assertEqual(events[-1]["step"], 201)
        self.assertEqual(events[-1]["phase"], "error")
        self.assertEqual(events[-1]["error"], "RuntimeError")
        self.assertEqual(events[-1]["op"], "sum3")
        with self.assertRaises(ValueError):
            validate(self.root)


if __name__ == "__main__":
    unittest.main()
