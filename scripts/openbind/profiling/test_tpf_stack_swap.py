"""Check the fixed schedule swap against the archived diagnostic interface."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_stack_trace as old
from scripts.openbind.profiling import tpf_stack_swap as swap


def example():
    with patch.object(swap.trace.combo, "ORDERS", swap.exchange()):
        return dict(old.example(), swap_job=9785)


class Swap(unittest.TestCase):
    def test_positions(self):
        original = swap.trace.combo.ORDERS
        new = swap.exchange()
        self.assertEqual(original[:2], new[:2])
        for a, b in zip(original[2:], new[2:], strict=True):
            for key in ("attention", "projections"):
                self.assertEqual(a.index(key), b.index(key))
            self.assertEqual(a.index("both"), b.index("installed"))
            self.assertEqual(a.index("installed"), b.index("both"))
        self.assertEqual((new[5][0], new[11][3]), ("installed", "installed"))
        with patch.object(swap.trace, "run", side_effect=old.example):
            data = swap.run()
        self.assertIs(original, swap.trace.combo.ORDERS)
        self.assertEqual(swap.validate(data), example())
        self.assertEqual(data["summary"]["both"]["gc2_ms"], 200)

    def test_reject(self):
        original = swap.trace.combo.ORDERS
        for bad in (
            old.example(),
            dict(old.example(), swap_job=9785),
            dict(example(), swap_job=9785.0),
        ):
            with self.assertRaises(ValueError):
                swap.validate(bad)
            self.assertIs(original, swap.trace.combo.ORDERS)


if __name__ == "__main__":
    unittest.main()
