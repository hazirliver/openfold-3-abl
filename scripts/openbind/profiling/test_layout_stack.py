"""Validate the projection layout census and balanced stack protocol."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import local
from types import SimpleNamespace

from scripts.openbind.profiling import layout_stack as bench
from scripts.openbind.profiling import layout_stack_probe as probe


class StackTests(unittest.TestCase):
    def test_backward_worker_owns_schedule(self):
        state = local()
        state.grid = 12
        module = SimpleNamespace(
            set_blocks=lambda grid: setattr(state, "grid", grid),
            parts=lambda: state.receipt,
        )

        def native():
            state.receipt = 4 if state.grid == 1024 else 0
            return state.grid

        setattr(module, bench.wave.sr.ENTRY, native)
        with ThreadPoolExecutor(max_workers=1) as engine:
            for split, grid in ((True, 1024), (False, -1), (True, 1024)):
                actual = engine.submit(bench.launch_direct, module, split)
                self.assertEqual(actual.result(), grid)
        self.assertEqual(state.grid, 12)
        module.parts = lambda: 0
        with self.assertRaises(ValueError):
            bench.launch_direct(module, True)

    def test_orders(self):
        probe.evidence()
        for i in range(2, len(bench.ORDERS), 4):
            for slot in zip(*bench.ORDERS[i : i + 4], strict=True):
                self.assertEqual(set(slot), set(bench.ARMS))
        self.assertEqual([bench.KEEP[k] for k in bench.ARMS], [0, 0, 0, 1])

    def test_strides(self):
        path = (
            probe.rerun.ROOT / "docs/research/profiling/hopper-20261228/retention.json"
        )
        layout = json.loads(path.read_bytes())["layout"]
        self.assertEqual(bench.copy_counts(layout)["qkv"], 288)
        for r in layout["copies"]:
            r[5] = True
        self.assertEqual(bench.copy_counts(layout), dict(qkv=0, total_copy_bytes=0))


if __name__ == "__main__":
    unittest.main()
