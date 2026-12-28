"""Synthetic training-loader handoffs. No CUDA runtime or model required."""

import importlib.util
import json
import pickle
import random
import sys
import unittest
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import queue_thread as probe


def example(count=44):
    return dict(
        batches=count,
        prefetch=8,
        threaded=True,
        draws=[
            dict(
                ordinal=i,
                wait_ns=40,
                ready_minus_request_ns=20 if i % 2 else -80,
                cpu_unpinned=4,
            )
            for i in range(1, count + 1)
        ],
    )


def record(rank, count):
    return dict(
        rank=rank,
        deliveries=example(count),
        resources=[
            dict(
                step=step,
                fds=100 + rank,
                fd_limit=8192,
                shared_free=2**31,
                shared_total=2**32,
                peak_kib=2**20,
            )
            for step in (201, 220, 200 + count)
        ],
    )


class ReceiptTest(unittest.TestCase):
    def test_receipts(self):
        for n in (44, 200):
            probe.validate(json.loads(json.dumps(example(n))), n)
        for key, value in (
            ("ordinal", 2),
            ("cpu_unpinned", 0),
            ("wait_ns", -1),
            ("ready_minus_request_ns", 41),
            ("wait_ns", True),
            ("unknown", 1),
        ):
            row = example()
            row["draws"][0][key] = value
            with self.assertRaises(ValueError):
                probe.validate(row, 44)
        with self.assertRaises(ValueError):
            probe.validate(example(200), 44)
        with self.assertRaises(ValueError):
            probe.validate(example(24), 24)

    def test_windows_and_snapshots(self):
        attempt = Path("example")
        for n in (44, 200):
            rows = {attempt / f"rank-{i}/receiver.json": record(i, n) for i in range(8)}
            with (
                patch.object(Path, "glob", return_value=list(rows)),
                patch.object(Path, "is_symlink", return_value=False),
                patch.object(
                    Path,
                    "read_bytes",
                    lambda p, rows=rows: json.dumps(rows[p]).encode(),
                ),
            ):
                result = probe.prefix_stats(attempt, count=n)
                self.assertEqual(result["warmup"]["deliveries"], 160)
                self.assertEqual(result["timed"]["deliveries"], (n - 20) * 8)
                self.assertEqual(result["timed"]["ready"], (n - 20) * 4)
                self.assertEqual(result["timed"]["unpinned"], (n - 20) * 32)
                self.assertEqual(result["max_open_fds"], 107)
                if n == 44:
                    self.assertEqual(result, probe.prefix_stats(attempt))
                else:
                    with self.assertRaises(ValueError):
                        probe.prefix_stats(attempt)
                final = rows[attempt / "rank-7/receiver.json"]
                final["resources"][-1]["step"] -= 1
                with self.assertRaises(ValueError):
                    probe.prefix_stats(attempt, count=n)

    def test_reject_invalid_epoch_receipts(self):
        for mutate in (
            lambda row: row["deliveries"]["draws"][-1].update(ordinal=199),
            lambda row: row["deliveries"]["draws"][-1].update(cpu_unpinned=0),
            lambda row: row["deliveries"]["draws"].pop(),
            lambda row: row["deliveries"]["draws"].append({}),
            lambda row: row["resources"][-1].update(step=244),
            lambda row: row["resources"][0].update(shared_free=0),
            lambda row: row["resources"][1].update(fds=8192),
            lambda row: row.update(rank=True),
        ):
            row = record(1, 200)
            mutate(row)
            with self.assertRaises(ValueError):
                probe.check_record(row, 1, count=200)
        for n in (True, 44.0, 45, 199, 201):
            with self.assertRaises(ValueError), probe.training_prefix(0, count=n):
                self.fail("Accepted a count outside the two fixed scopes")
            with self.assertRaises(ValueError):
                probe.validate_resources(record(0, 44)["resources"], n)

    def test_plain_picklable_envelope(self):
        wrapped = probe._Collate(first)([{"x": 1}])
        self.assertNotIsInstance(wrapped, (Mapping, Sequence))
        rebuilt = pickle.loads(pickle.dumps(wrapped))
        self.assertEqual(rebuilt, wrapped)
        self.assertIs(rebuilt.pin_memory().data, rebuilt.data)


class OpaqueSequence(Sequence):
    """Any recursive pinning of this metadata would fail."""

    def __len__(self):
        raise AssertionError("Metadata traversed")

    def __getitem__(self, index):
        raise AssertionError("Metadata traversed")


class TinyDataset:
    def __len__(self):
        return 200

    def __getitem__(self, index):
        import numpy as np
        import torch

        base = torch.arange(16, dtype=torch.int32) + index
        return dict(
            index=index,
            value=base,
            nested=[{0: base, 1: base[2:14].view(3, 4).t()}],
            draw=(random.random(), np.random.random(), torch.rand(2)),
            metadata=OpaqueSequence(),
        )


class PrefixDataset(TinyDataset):
    def __len__(self):
        return 1600

    def __getitem__(self, index):
        import torch

        return dict(super().__getitem__(index), token_mask=torch.ones(1, 768))


class PrefixData:
    def __init__(self):
        import torch

        self.trainer = SimpleNamespace(
            world_size=8,
            num_devices=8,
            num_nodes=1,
            local_rank=0,
            global_rank=0,
            train_dataloader=None,
            datamodule=self,
        )
        self.epoch_len = 1600
        self.data_seed = 42
        self.next_epoch = 1
        self.generators = {"train": torch.Generator().manual_seed(56)}
        self.datasets_by_mode = {"train": PrefixDataset()}
        self.crop = SimpleNamespace(token_crop=SimpleNamespace(token_budget=768))
        self.multi_dataset_config = SimpleNamespace(
            get_config_for_mode=lambda mode: SimpleNamespace(configs=[self])
        )

    def train_dataloader(self):
        import torch

        dataset = self.datasets_by_mode["train"]
        self.sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=8, rank=0, shuffle=False, seed=42
        )
        self.sampler.set_epoch(self.next_epoch)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            sampler=self.sampler,
            num_workers=1,
            generator=self.generators["train"],
            collate_fn=first,
            worker_init_fn=worker_init,
            prefetch_factor=8,
            multiprocessing_context="forkserver",
            timeout=30,
        )

    def val_dataloader(self):
        return loader()


def first(samples):
    return samples[0]


def worker_init(index):
    if index != 0:
        raise ValueError("Unexpected worker")


def loader():
    import torch

    return torch.utils.data.DataLoader(
        TinyDataset(),
        batch_size=1,
        num_workers=1,
        prefetch_factor=8,
        collate_fn=first,
        worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(42),
        multiprocessing_context="forkserver",
        timeout=30,
    )


@contextmanager
def simulated_cuda():
    """Allow the real 2.10 background thread to run entirely on CPU."""
    import torch

    rng = torch.arange(4, dtype=torch.uint8)
    with ExitStack() as stack:
        for obj, fields in (
            (
                torch.accelerator,
                dict(
                    is_available=True,
                    current_accelerator=torch.device("cuda"),
                    current_device_index=0,
                ),
            ),
            (
                torch.cuda,
                dict(
                    is_initialized=True,
                    is_current_stream_capturing=False,
                    current_device=0,
                    get_rng_state=rng,
                ),
            ),
        ):
            for name, val in fields.items():
                stack.enter_context(patch.object(obj, name, return_value=val))
        device = stack.enter_context(
            patch.object(torch.accelerator, "set_device_index")
        )
        pin = stack.enter_context(
            patch.object(
                torch.Tensor,
                "pin_memory",
                side_effect=AssertionError("Unexpected pin copy"),
            )
        )
        yield rng, device, pin


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "Requires PyTorch and NumPy",
)
class LoaderTest(unittest.TestCase):
    def setUp(self):
        import torch

        if not str(torch.__version__).startswith(
            "2.10."
        ) or not sys.platform.startswith("linux"):
            self.skipTest("Requires PyTorch 2.10 on Linux")

    def test_actual_forkserver_loader_and_pin_loop(self):
        import torch
        from torch.utils.data.dataloader import (
            _MultiProcessingDataLoaderIter as Iterator,
        )

        control = loader()
        before = torch.get_rng_state()
        expected = list(control)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        trial = loader()
        with simulated_cuda() as (_, device, pin), probe.install(trial) as check:
            original = Iterator._next_data

            def next_data(iterator):
                return (
                    check.fetch(iterator, original)
                    if check.owns(iterator)
                    else original(iterator)
                )

            with patch.object(Iterator, "_next_data", next_data):
                with probe.startup_guard():
                    it = iter(trial)
                    self.addCleanup(it._shutdown_workers)
                    first_batch = next(it)
                self.assertTrue(check.owns(it))
                self.assertTrue(it._pin_memory_thread.is_alive())
                self.assertIs(check.thread, it._pin_memory_thread)
                self.assertIsNot(check.thread, current_thread())
                with self.assertRaises(ValueError):
                    check.receipt(44)
                for i, ref in enumerate(expected):
                    got = first_batch if not i else next(it)
                    self.assertIs(type(got), dict)
                    self.assertEqual(got["index"], i)
                    self.assertEqual(got["draw"][:2], ref["draw"][:2])
                    self.assertTrue(torch.equal(got["draw"][2], ref["draw"][2]))
                    self.assertIsInstance(got["metadata"], OpaqueSequence)
                    base, view = got["value"], got["nested"][0][1]
                    self.assertIs(base, got["nested"][0][0])
                    self.assertEqual(
                        base.untyped_storage().data_ptr(),
                        view.untyped_storage().data_ptr(),
                    )
                    self.assertTrue(base.is_shared() and not base.is_pinned())
                    self.assertEqual(view.storage_offset(), 2)
                    self.assertEqual(view.stride(), (1, 4))
                    self.assertTrue(torch.equal(base, ref["value"]))
                    self.assertTrue(torch.equal(view, ref["nested"][0][1]))
                    if i == 43:
                        prefix = check.receipt(44)
                self.assertEqual(prefix, check.receipt(44))
                receipt = check.receipt(200)
                self.assertTrue(all(r["cpu_unpinned"] == 4 for r in receipt["draws"]))
                with self.assertRaises(StopIteration):
                    next(it)
                self.assertFalse(it._pin_memory_thread.is_alive())
                self.assertEqual(receipt, check.receipt(200))
            device.assert_called_once_with(0)
            pin.assert_not_called()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(
            torch.equal(control.generator.get_state(), trial.generator.get_state())
        )
        self.assertIs(trial.collate_fn, first)
        self.assertFalse(trial.pin_memory)

    def test_incorrect_loader_or_capture(self):
        import torch

        with simulated_cuda():
            for key, value in (
                ("pin_memory", True),
                ("prefetch_factor", 2),
                ("in_order", False),
                ("generator", None),
            ):
                obj = loader()
                setattr(obj, key, value)
                with self.assertRaises(ValueError), probe.install(obj):
                    pass
            for key, value in (
                ("is_initialized", False),
                ("is_current_stream_capturing", True),
            ):
                with patch.object(torch.cuda, key, return_value=value):
                    with self.assertRaises(ValueError), probe.install(loader()):
                        pass
                    with self.assertRaises(ValueError), probe.startup_guard():
                        pass
            obj = loader()
            with self.assertRaises(RuntimeError), probe.install(obj):
                raise RuntimeError("Example startup failure")
            self.assertIs(obj.collate_fn, first)
            self.assertFalse(obj.pin_memory)

    def test_unwrap_and_thread_checks(self):
        import torch

        obj = loader()
        with simulated_cuda(), probe.install(obj) as check:
            thread = SimpleNamespace(is_alive=lambda: True)
            it = SimpleNamespace(
                _collate_fn=obj.collate_fn,
                _pin_memory=True,
                _pin_memory_device="cuda",
                _data_queue=probe.Queue(),
                _worker_result_queue=object(),
                _rcvd_idx=1,
                _pin_memory_thread=thread,
            )
            batch = {"x": torch.ones(3)}
            envelope = probe._Envelope(1, batch)
            for invalid in (
                batch,
                envelope,
                envelope.pin_memory(),
                probe._Ready(2, batch, thread, 1),
            ):
                with self.assertRaises(ValueError):
                    check.fetch(it, lambda _, value=invalid: value)
            ready = probe._Ready(1, batch, thread, 1)
            with (
                patch.object(torch.Tensor, "is_pinned", return_value=True),
                self.assertRaises(ValueError),
            ):
                check.fetch(it, lambda _: ready)
            self.assertIs(check.fetch(it, lambda _: ready), batch)
            with self.assertRaises(ValueError):
                check.fetch(it, lambda _: ready)
            with self.assertRaises(ValueError):
                check.fetch(object(), lambda _: ready)

    def test_rng_guard_reports_changes(self):
        import torch

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with simulated_cuda() as (rng, _, _):
            with self.assertRaises(ValueError), probe.startup_guard():
                rng[0] += 1
            with self.assertRaises(ValueError), probe.startup_guard():
                torch.rand(1)

    @contextmanager
    def training(self, data, **kwargs):
        import torch

        types = ("train", torch.utils.data.DistributedSampler, first)
        with (
            simulated_cuda(),
            patch.object(probe, "_training_types", return_value=types),
            probe.training_prefix(0, **kwargs) as state,
        ):
            state.attach(data.trainer)
            yield state

    def test_scoped_iterator_preserves_markers_and_cleans_up_early(self):
        import torch
        from torch.utils.data.dataloader import (
            _MultiProcessingDataLoaderIter as Iterator,
        )

        data = PrefixData()
        expected_generator = torch.Generator().manual_seed(56)
        expected_seed = (
            torch.empty((), dtype=torch.int64)
            .random_(generator=expected_generator)
            .item()
        )
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with self.training(data) as state:
            unrelated = data.val_dataloader()
            self.assertNotIn("_get_iterator", vars(unrelated))
            self.assertFalse(unrelated.pin_memory)
            self.assertNotIn("train_dataloader", vars(PrefixData()))
            training = data.trainer.train_dataloader = data.train_dataloader()
            with self.assertRaises(ValueError):
                data.train_dataloader()
            it = iter(training)
            self.assertTrue(it._pin_memory_thread.is_alive())
            self.assertEqual(it._base_seed, expected_seed)
            self.assertIs(training.sampler, data.sampler)
            self.assertIs(training.generator, data.generators["train"])
            self.assertFalse(training.pin_memory)
            self.assertIs(training.collate_fn, first)
            with self.assertRaises(ValueError):
                iter(training)
            # The actual replay callback restores global state here.
            torch.rand(1)
            before = torch.get_rng_state()
            raw = Iterator._next_data
            delivered = []

            def marked(iterator):
                ready = raw(iterator)
                delivered.append(id(ready.data))
                return ready

            with patch.object(Iterator, "_next_data", marked):
                for i in range(45):
                    got = next(it)
                    self.assertIs(type(got), dict)
                    self.assertEqual(got["index"], 8 * i)
                    self.assertEqual(delivered[-1], id(got))
                    self.assertEqual(it._send_idx, 8 + i + 1)
                    self.assertTrue(got["token_mask"].is_shared())
                    self.assertFalse(got["token_mask"].is_pinned())
                    if i == 42:
                        with self.assertRaises(ValueError):
                            state.receipt()
                    if i == 43:
                        receipt = state.receipt()
                with self.assertRaises(ValueError):
                    next(it)
            self.assertEqual(len(delivered), 45)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(
                torch.equal(
                    training.generator.get_state(), expected_generator.get_state()
                )
            )
        self.assertEqual(state.receipt(), receipt)
        probe.validate(receipt, 44)
        self.assertTrue(all(x["cpu_unpinned"] == 5 for x in receipt["draws"]))
        self.assertNotIn("train_dataloader", vars(data))
        self.assertNotIn("_get_iterator", vars(training))
        self.assertNotIn("_next_data", vars(it))
        self.assertFalse(it._pin_memory_thread.is_alive())
        self.assertTrue(it._data_queue.empty())
        self.assertTrue(all(not w.is_alive() for w in it._workers))

    def test_full_epoch_and_native_exhaustion(self):
        import torch

        data = PrefixData()
        before = torch.get_rng_state()
        expected = torch.Generator().manual_seed(56)
        torch.empty((), dtype=torch.int64).random_(generator=expected)
        with self.training(data, count=200) as state:
            training = data.trainer.train_dataloader = data.train_dataloader()
            it = iter(training)
            for i in range(200):
                got = next(it)
                self.assertEqual(got["index"], i * 8)
                self.assertEqual(it._send_idx, min(200, 8 + i + 1))
                self.assertTrue(got["token_mask"].is_shared())
                self.assertFalse(got["token_mask"].is_pinned())
                if i == 198:
                    with self.assertRaises(ValueError):
                        state.receipt()
            receipt = state.receipt()
            probe.validate(receipt, 200)
            self.assertTrue(all(r["cpu_unpinned"] == 5 for r in receipt["draws"]))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(
                torch.equal(expected.get_state(), training.generator.get_state())
            )
            with self.assertRaises(StopIteration):
                next(it)
            self.assertFalse(it._pin_memory_thread.is_alive())
            self.assertEqual(receipt, state.receipt())
        self.assertEqual(len(state.check.draws), 200)
        self.assertFalse(state.check.thread.is_alive())
        self.assertTrue(it._data_queue.empty())
        self.assertTrue(all(not w.is_alive() for w in it._workers))
        self.assertNotIn("train_dataloader", vars(data))
        self.assertNotIn("_get_iterator", vars(training))
        self.assertNotIn("_next_data", vars(it))

    def test_reject_setup_rng_consumption(self):
        import torch

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

        class Changed(PrefixData):
            def train_dataloader(self):
                training = super().train_dataloader()
                torch.rand(1, generator=self.source)
                return training

        for private in (True, False):
            data = Changed()
            data.source = data.generators["train"] if private else None
            with self.assertRaises(ValueError), self.training(data, count=200):
                data.train_dataloader()
                self.fail("Accepted an unintended loader RNG advance")

    def test_prefix_abort(self):
        data = PrefixData()
        with self.assertRaisesRegex(RuntimeError, "abort"), self.training(data):
            training = data.trainer.train_dataloader = data.train_dataloader()
            it = iter(training)
            next(it)
            raise RuntimeError("abort")
        self.assertFalse(it._pin_memory_thread.is_alive())
        self.assertNotIn("train_dataloader", vars(data))
        self.assertNotIn("_get_iterator", vars(training))
        self.assertNotIn("_next_data", vars(it))

    @unittest.skipUnless(
        importlib.util.find_spec("pytorch_lightning"), "Requires Lightning"
    )
    def test_lightning_request_and_fetcher(self):
        for count in (44, 200):
            with self.subTest(count=count):
                self.lightning_request_and_fetcher(count)

    def lightning_request_and_fetcher(self, count):
        from pytorch_lightning.loops.fetchers import _PrefetchDataFetcher
        from pytorch_lightning.trainer.connectors.data_connector import (
            _request_dataloader,
        )
        from pytorch_lightning.utilities.combined_loader import CombinedLoader

        data = PrefixData()
        with self.training(data, count=count) as state:
            source = SimpleNamespace(dataloader=data.train_dataloader)
            training = _request_dataloader(source)
            combined = CombinedLoader(training, "max_size_cycle")
            data.trainer.train_dataloader = combined.iterables
            fetcher = _PrefetchDataFetcher()
            fetcher.setup(combined)
            iter(fetcher)
            self.assertEqual(fetcher.length, 200)
            for i in range(count):
                batch, index, stream = next(fetcher)
                self.assertEqual((batch["index"], index, stream), (8 * i, i, 0))
            self.assertEqual(len(state.check.draws), count)
            probe.validate(state.receipt(), count)
            fetcher.teardown()
        self.assertFalse(state.check.thread.is_alive())
        self.assertNotIn("_get_iterator", vars(training))
        for args, _ in getattr(training, "__pl_attrs_record", []):
            self.assertNotIn(args[0], ("_get_iterator", "collate_fn", "pin_memory"))

    def test_invalid_prefix_scope_and_replaced_generator(self):
        import torch

        for obj, key, value in (
            ("trainer", "num_nodes", 2),
            ("trainer", "num_devices", 4),
            ("trainer", "train_dataloader", loader()),
            ("crop", "token_budget", 384),
            ("data", "data_seed", 43),
            ("data", "next_epoch", 0),
        ):
            data = PrefixData()
            target = {
                "trainer": data.trainer,
                "crop": data.crop.token_crop,
                "data": data,
            }[obj]
            setattr(target, key, value)
            with (
                self.subTest(key=key),
                self.assertRaises(ValueError),
                self.training(data),
            ):
                data.train_dataloader()
                self.fail("Accepted a mismatched training scope")
        data = PrefixData()
        with self.assertRaises(ValueError), self.training(data):
            training = data.trainer.train_dataloader = data.train_dataloader()
            data.generators["train"] = torch.Generator()
            iter(training)
            self.fail("Accepted a replacement generator")
        with self.assertRaises(ValueError), self.training(PrefixData()):
            pass


if __name__ == "__main__":
    unittest.main()
