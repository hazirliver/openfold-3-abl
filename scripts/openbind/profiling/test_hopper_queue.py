import json
import unittest
from pathlib import Path

from scripts.openbind.profiling.hopper_queue import simulate

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "docs/research/profiling/h100-20261223/exports/panel/M01-timeline.json"
)


def synthetic(depth=2):
    # Every update is 1000ms, with 100ms of CPU work unconditionally ready.
    start = 3 - 1000 * depth
    rows = [
        dict(
            rank=i,
            wait=[0, 3],
            arrival=850,
            end=1000,
            worker=dict(
                create_all_features=[start, start + 100],
                create_msa_features=[start, start + 90],
                collate=[start + 100, start + 110],
            ),
        )
        for i in range(8)
    ]
    return {str(i): dict(ranks=rows) for i in range(221, 401)}


class QueueTest(unittest.TestCase):
    def test_detach(self):
        data = synthetic(8)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            simulate(data, 8, reference_depth=8, detach_fraction=0.5)
        for row in data["221"]["ranks"]:
            row["ipc"] = {"detach_ms": 2}
        self.assertEqual(simulate(data, 8, reference_depth=8, detach_fraction=0.5), 1)
        data["221"]["ranks"][4]["ipc"]["detach_ms"] = 0
        self.assertEqual(simulate(data, 8, reference_depth=8, detach_fraction=1), 0)
        data["221"]["ranks"][4]["ipc"]["detach_ms"] = 5
        with self.assertRaisesRegex(ValueError, "descriptor"):
            simulate(data, 8, reference_depth=8, detach_fraction=1)

    def test_depth_eight_source(self):
        data = synthetic(8)
        self.assertEqual(simulate(data, 8, reference_depth=8), 0)
        self.assertEqual(simulate(data, 16, before_ms=30, reference_depth=8), 30)
        with self.assertRaises(ValueError):
            simulate(data, 4, reference_depth=8)
        with self.assertRaisesRegex(ValueError, "Queue order"):
            simulate(data, 8)

    def test_fast_loader(self):
        data = synthetic()
        for depth in (2, 4, 8):
            self.assertEqual(simulate(data, depth), 0)
            self.assertEqual(simulate(data, depth, msa_fraction=0.5), 0)
            self.assertEqual(simulate(data, depth, before_ms=40, after_ms=25), 65)

    def test_invalid(self):
        data = synthetic()
        with self.assertRaises(ValueError):
            simulate(data, 1)
        with self.assertRaises(ValueError):
            simulate(data, 2, msa_fraction=1.2)
        data["222"]["ranks"].reverse()
        with self.assertRaises(ValueError):
            simulate(data, 4)

    @unittest.skipUnless(SOURCE.is_file(), "M01 trace not included")
    def test_calibration(self):
        data = json.loads(SOURCE.read_text())
        self.assertEqual(simulate(data, 2), 0)
        self.assertAlmostEqual(simulate(data, 2, msa_fraction=0.2), 650.9, delta=0.1)
        savings = [simulate(data, d) for d in (2, 4, 8, 16)]
        self.assertEqual(sorted(savings), savings)
        self.assertGreater(savings[1], 0)
        for depth in (2, 4, 8):
            additional = simulate(data, depth, before_ms=265.7) - simulate(data, depth)
            self.assertTrue(0 < additional < 265.7)
