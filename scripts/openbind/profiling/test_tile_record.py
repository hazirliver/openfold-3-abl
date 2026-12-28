"""Exercise the passive recorder on synthetic CPU checkpoints and private receipts."""

import importlib.util
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compile_chunk as chunks
from scripts.openbind.profiling import tile_coverage, tile_record


class Receipts(unittest.TestCase):
    def test_complete_prefix_only(self):
        empty = dict(height=17, active_0=0, active_1=0, active=0, density=0.0)
        for side in tile_coverage.TILES:
            empty[f"tiles_{side}"] = empty[f"covered_{side}"] = 0
        steps = [dict(step=i, calls=32, coverage=empty) for i in range(201, 245)]
        data = dict(rank=1, steps=steps)
        self.assertEqual(tile_record.validate(data, 1), [empty] * 44)
        for bad in (
            dict(data, rank=True),
            dict(data, raw=[]),
            dict(data, steps=steps[1:]),
            dict(data, steps=steps[::-1]),
            dict(data, steps=[dict(steps[0], calls=31), *steps[1:]]),
            dict(data, steps=[dict(steps[0], coverage={}), *steps[1:]]),
            dict(data, steps=[dict(steps[0], coverage=None), *steps[1:]]),
            dict(
                data,
                steps=[dict(steps[0], coverage=dict(empty, flag=True)), *steps[1:]],
            ),
        ):
            with self.assertRaises(ValueError):
                tile_record.validate(bad, 1)
        for heights in ([17] * 43, [17] * 43 + [18]):
            with self.assertRaises(ValueError):
                tile_record.validate(data, 1, heights)


def _expression(x, *, reference, eps):
    # Squaring saves x for backward, triggering non-reentrant recomputation.
    return (x.square() * eps).sum()


def _dispatch(x, reference):
    return chunks.dispatch(_expression, x, reference=reference, eps=0.5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
class Recorder(unittest.TestCase):
    def setUp(self):
        from torch._inductor import config

        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.directory / "tile-counts.json"
        self.enterContext(patch.dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="2"))
        self.enterContext(config.patch(compile_threads=2))
        self.enterContext(patch.object(chunks, "_BACKEND", "eager"))

    @contextmanager
    def recording(self):
        original = chunks._Tracker.call, chunks._Tracker.finish_step
        try:
            with tile_record.record(1, self.directory):
                tracker = chunks.install(1)
                try:
                    yield tracker
                finally:
                    tracker.remove()
        finally:
            self.assertIsNone(chunks._active)
            self.assertIs(chunks._Tracker.call, original[0])
            self.assertIs(chunks._Tracker.finish_step, original[1])

    @staticmethod
    def sample(n):
        import torch

        x = torch.ones(1, 2, n, 3, requires_grad=True)
        c = torch.ones(1, 1, n, n)
        mask = torch.zeros(1, 2, n, n, dtype=torch.bool)
        mask[0, 0, 0, -1] = mask[0, 1, -1, 0] = True
        return x, (None, c, mask, None)

    def test_checkpoint_prefix(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        heights = [17, 33, 19, 48] * 11
        state = torch.get_rng_state()
        with self.recording() as tracker:
            for step, n in enumerate(heights, 201):
                x, reference = self.sample(n)
                terms = [
                    checkpoint(_dispatch, x, reference, use_reentrant=False)
                    for _ in range(16)
                ]
                self.assertEqual(tracker.calls, 16)
                sum(terms).backward()
                self.assertTrue(torch.equal(x.grad, x * 16))
                row = tracker.finish_step(step)
                self.assertEqual(
                    (row["calls"], row["graphs"], row["height"]), (32, 1, n)
                )
                self.assertFalse(self.path.exists())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        data = json.loads(self.path.read_text())
        rows = tile_record.validate(data, 1, heights)
        self.assertEqual([row["active"] for row in rows], [2] * 44)

    def test_abort_on_changed_reference(self):
        for change in ("version", "replacement", "short"):
            with (
                self.subTest(change=change),
                self.assertRaises(ValueError),
                self.recording() as tracker,
            ):
                x, reference = self.sample(17)
                _dispatch(x, reference)
                if change == "version":
                    reference[2].zero_()
                    _dispatch(x, reference)
                elif change == "replacement":
                    _dispatch(x, self.sample(17)[1])
                else:
                    tracker.finish_step(201)
                self.fail("Invalid update made it past the recorder")
            self.assertFalse(self.path.exists())

    def test_rng_and_early_exit(self):
        import torch

        observe = tile_coverage.observe

        def changed(reference):
            torch.rand(())
            return observe(reference)

        with (
            torch.random.fork_rng(devices=[]),
            patch.object(tile_coverage, "observe", changed),
            self.assertRaises(ValueError),
            self.recording(),
        ):
            _dispatch(*self.sample(17))
            self.fail("Changed RNG went undetected")
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError), self.recording():
            pass
        self.assertFalse(self.path.exists())
