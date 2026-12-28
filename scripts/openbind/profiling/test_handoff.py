"""Local parity, storage-count and cleanup tests for the trainer handoff probe."""

import multiprocessing as mp
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import queues, resource_sharer
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling.verify_handoff import measure


class TinyIterator:
    """Use the same timed Queue.get and refill sequence as the loader."""

    def __init__(self):
        self._data_queue = self._worker_result_queue = mp.get_context("spawn").Queue()

    def _try_put_index(self):
        pass

    def __next__(self):
        value = self._data_queue.get(timeout=5)
        self._try_put_index()
        return value

    def close(self):
        self._data_queue.close()
        self._data_queue.join_thread()


class ViewDataset:
    def __len__(self):
        return 4

    def __getitem__(self, index):
        import torch

        # Equal values and strides. Even items use six different storages,
        # odd items use six views of a single backing allocation.
        views = torch.arange(36, dtype=torch.int32).reshape(6, 2, 3).unbind()
        return [{i: v.T if index % 2 else v.T.clone() for i, v in enumerate(views)}]


def snapshot(iterator):
    queue = iterator._data_queue
    return (
        queue.get,
        queue._poll,
        queue._recv_bytes,
        iterator._try_put_index,
        vars(queues._ForkingPickler)["loads"],
        resource_sharer.DupFd.detach,
    )


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux resource sharer")
class HandoffTest(unittest.TestCase):
    def assert_times(self, row, descriptors):
        self.assertTrue(all(type(v) is int and v >= 0 for v in row.values()))
        for phase in ("queue", "poll", "recv", "unpickle", "refill"):
            self.assertEqual(row[phase + "_calls"], 1)
        self.assertGreater(row["wire_bytes"], 0)
        self.assertGreaterEqual(row["elapsed_ns"], row["queue_ns"] + row["refill_ns"])
        self.assertGreaterEqual(
            row["queue_ns"], row["poll_ns"] + row["recv_ns"] + row["unpickle_ns"]
        )
        self.assertEqual(row["detach_calls"], descriptors)
        self.assertGreaterEqual(row["unpickle_ns"], row["detach_ns"])
        self.assertGreaterEqual(row["detach_ns"], row["detach_max_ns"])
        self.assertEqual(row["detach_max_ns"] > 0, descriptors > 0)

    def test_storage_counts_and_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires torch")
        loader = torch.utils.data.DataLoader(
            ViewDataset(),
            num_workers=1,
            batch_size=None,
            pin_memory=False,
            timeout=30,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(42),
        )
        iterator = iter(loader)
        self.addCleanup(iterator._shutdown_workers)
        before = snapshot(iterator)
        expected = [next(iterator), next(iterator)]
        for ref, count in zip(expected, (6, 1), strict=True):
            state = torch.get_rng_state()
            with measure(iterator) as row:
                actual = next(iterator)
            self.assertEqual(before, snapshot(iterator))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.testing.assert_close(actual, ref, rtol=0, atol=0, check_stride=True)
            self.assertEqual(
                len({t.untyped_storage().data_ptr() for t in actual[0].values()}), count
            )
            self.assert_times(row, count)
        with self.assertRaises(StopIteration), measure(iterator) as exhausted:
            next(iterator)
        self.assertEqual(exhausted["queue_calls"], 0)
        self.assertEqual(before, snapshot(iterator))

    def test_unpickle_exception_and_recovery(self):
        iterator = TinyIterator()
        self.addCleanup(iterator.close)
        original = snapshot(iterator)
        expected = ValueError("synthetic decode error")

        def fail(data):
            raise expected

        iterator._data_queue.put(7)
        with patch.object(queues._ForkingPickler, "loads", staticmethod(fail)):
            before = snapshot(iterator)
            with self.assertRaises(ValueError) as caught, measure(iterator) as row:
                next(iterator)
            self.assertIs(caught.exception, expected)
            self.assertEqual(row["queue_calls"], 1)
            self.assertEqual(row["unpickle_calls"], 1)
            self.assertEqual(row["refill_calls"], 0)
            self.assertEqual(before, snapshot(iterator))
        iterator._data_queue.put(8)
        with measure(iterator) as retry:
            self.assertEqual(next(iterator), 8)
        self.assert_times(retry, 0)
        self.assertEqual(original, snapshot(iterator))

    def test_scope_and_partial_setup(self):
        iterator = TinyIterator()
        self.addCleanup(iterator.close)
        before = snapshot(iterator)
        broken = SimpleNamespace(**vars(iterator))
        with self.assertRaises(AttributeError), measure(broken):
            self.fail("Missing refill hook")
        self.assertEqual(before, snapshot(iterator))
        with self.assertRaises(ValueError), measure(object()):
            self.fail("Missing worker queue")

    def test_unrelated_traffic_and_nested_probe(self):
        iterator, other = TinyIterator(), TinyIterator()
        self.addCleanup(iterator.close)
        self.addCleanup(other.close)
        before = snapshot(iterator)
        other._data_queue.put(1)
        iterator._data_queue.put(2)
        iterator._data_queue.put(3)
        with ThreadPoolExecutor(max_workers=1) as pool, measure(iterator) as row:
            with self.assertRaises(RuntimeError), measure(other):
                self.fail("Overlapping probes must be rejected")
            self.assertEqual(next(other), 1)
            self.assertEqual(pool.submit(next, iterator).result(timeout=10), 2)
            self.assertEqual(next(iterator), 3)
        self.assert_times(row, 0)
        self.assertEqual(before, snapshot(iterator))


if __name__ == "__main__":
    unittest.main()
