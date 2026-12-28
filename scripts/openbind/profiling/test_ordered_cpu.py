"""Run the real CPU DataLoader including forkserver initialization and IPC."""

import importlib.util
import random
import unittest

from scripts.openbind.profiling import ordered_cpu as pool


class Draws:
    def __getitem__(self, index):
        import numpy as np
        import torch

        return (index, random.random(), float(np.random.random()), torch.rand(1).item())


def collate(rows):
    return (rows[0], random.random())


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class Pool(unittest.TestCase):
    def test_resumes_draw_and_collation(self):
        import torch

        source = torch.utils.data.DataLoader(
            Draws(),
            collate_fn=collate,
            num_workers=1,
            generator=torch.Generator().manual_seed(42),
            multiprocessing_context="forkserver",
        )
        order = [1, 3, 3, 1, 4, 0, 7, 3, 1, 8, 4, 0, 3, 1, 9]
        items = []

        def inspect(batch, i):
            self.assertEqual(batch[0][0], order[i])
            items.append(batch)
            return batch

        stats = pool.replay(source, order, inspect, native=False)
        self.assertEqual(items[:15], items[15:])
        self.assertNotEqual(items[1], items[2])
        self.assertEqual([s["workers"] for s in stats], [1, 2])
        self.assertEqual([s["depth"] for s in stats], [12, 12])

    def test_short_state(self):
        with self.assertRaisesRegex(ValueError, "Incomplete draw state"):
            pool.loader(None, (1, 2), (object(),))
