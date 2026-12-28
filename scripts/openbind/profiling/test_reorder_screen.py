"""Finite queue sensitivity, sorting scope and latest-rank timing."""

import unittest

from scripts.openbind.profiling import reorder_screen as model


class QueueTests(unittest.TestCase):
    def test_known_late_reordered_draw(self):
        d = model.Draw
        rows = [
            [d(1, 2, 10, 0, 10, 0), d(2, 2, 1, 0, 1, 10)],
            [d(1, 2, 1, 0, 1, 0), d(2, 2, 10, 0, 10, 10)],
        ]
        # The original takes 20. Sorting yields 1+10 with metadata and
        # supply available. The late draw instead delays the first slot to 10.
        self.assertEqual(
            list(model.simulate(rows, 2, ready="ideal")), [(9, 20, 2, 1, 0)]
        )
        self.assertEqual(
            list(model.simulate(rows, 2, ready="draw")), [(-1, 20, 2, 1, 1)]
        )
        self.assertEqual(
            list(model.simulate(rows, 2, ready="window")), [(-1, 20, 2, 1, 2)]
        )
        self.assertEqual(
            [v[0] for v in model.simulate(rows, 1, ready="window")], [0, 0]
        )

    def test_different_recycles_never_move(self):
        a = model.Draw(1, 1, 10, 1, 10, 0)
        b = model.Draw(2, 2, 1, 1, 10, 0)
        self.assertEqual(model.schedule([[a, b]], 2), [[a, b]])
        with self.assertRaises(ValueError):
            model.schedule([[a, b], [a, a]], 2)

    def test_late_draw_reproduces_reference(self):
        rows = [[model.Draw(1, 1, 10, 1, 10, 2), model.Draw(2, 1, 1, 1, 9, 0)]]
        self.assertEqual(
            [t[:2] for t in model.simulate(rows, 1, ready="draw")], [(0, 12), (0, 22)]
        )


if __name__ == "__main__":
    unittest.main()
